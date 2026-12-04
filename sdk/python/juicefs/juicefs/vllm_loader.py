# JuiceFS, Copyright 2026 Juicedata, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Built-in vLLM (``--load-format juicefs_xds``) and SGLang model loader plugin.

Auto-registered via the ``vllm.general_plugins`` entry point in ``setup.py`` so users
require 0 lines of code changes::

    JUICEFS_XDS_META=redis://... JUICEFS_XDS_SERVICE=jfs_xds \\
    vllm serve /mnt/jfs/Qwen3-VL-8B-Instruct --load-format juicefs_xds
"""

import json
import logging
import os
import re
import time

from .safetensors import iter_safetensors_device
from .xds_runtime import env_arena_bytes, import_torch, resolve_client_and_path, resolve_torch_device

logger = logging.getLogger(__name__)
LAST_LOAD_STATS: dict = {}

_PLUGIN_REGISTERED = False
_EXPERT_ID_RE = re.compile(r"(?:^|\.)experts\.(\d+)(?:\.|$)")


def _natural_sort_key(path: str):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", path)]


def juicefs_xds_weights_iterator(
    hf_weights_files,
    *,
    device=None,
    slab_size=None,
    local_expert_ids=None,
    is_unused_weight=None,
    stats=None,
    _torch=None,
    **resolve_kw,
):
    """fastsafetensors-isomorphic weights iterator for vLLM / SGLang over JuiceFS xDS."""
    torch = import_torch(_torch)
    dev = resolve_torch_device(torch, device)
    ordered = sorted((os.fspath(p) for p in hf_weights_files), key=_natural_sort_key)
    if not ordered:
        return

    client = resolve_kw.pop("client", None)
    jfs_files = []
    for fp in ordered:
        cli, jpath = resolve_client_and_path(fp, client=client, strict=True, **resolve_kw)
        if client is None:
            client = cli
        elif cli is not client:
            raise ValueError(f"Weight file {fp!r} belongs to a different JuiceFS volume.")
        jfs_files.append(jpath)

    allowed_experts = set(local_expert_ids) if local_expert_ids is not None else None

    def _keep(name: str) -> bool:
        if allowed_experts is not None:
            m = _EXPERT_ID_RE.search(name)
            if m is not None and int(m.group(1)) not in allowed_experts:
                return False
        return not (is_unused_weight is not None and is_unused_weight(name))

    filter_fn = _keep if (allowed_experts is not None or is_unused_weight is not None) else None
    yield from iter_safetensors_device(
        client,
        jfs_files,
        device=dev,
        slab_size=int(slab_size) if slab_size is not None else env_arena_bytes(),
        filter_fn=filter_fn,
        stats=stats,
        _torch=torch,
    )


def register_vllm_plugin() -> None:
    """vLLM ``vllm.general_plugins`` entry point: registers ``--load-format juicefs_xds``."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return

    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import BaseModelLoader, DefaultModelLoader, register_model_loader
    from vllm.model_executor.model_loader.weight_utils import (
        filter_mm_encoder_only_safetensors_files,
        filter_safetensors_files_by_weight_name,
    )

    @register_model_loader("juicefs_xds")
    class JuiceFSXDSModelLoader(DefaultModelLoader):
        """vLLM ModelLoader streaming safetensors directly into ``cuda:{local_rank}`` via xDS."""

        def __init__(self, load_config: LoadConfig):
            BaseModelLoader.__init__(self, load_config)
            extra = load_config.model_loader_extra_config
            self._extra_cfg = json.loads(extra) if isinstance(extra, str) and extra else dict(extra or {})
            self.local_expert_ids = None
            self._encoder_only_lm_prefixes = None
            self._encoder_only_weights_mapper = None
            self.enable_weights_track = self._extra_cfg.get("enable_weights_track")

        def _prepare_weights(self, model_name_or_path, subfolder, revision, fall_back_to_pt, allow_patterns_overrides):
            orig = self.load_config.load_format
            self.load_config.load_format = "safetensors"
            try:
                return super()._prepare_weights(model_name_or_path, subfolder, revision, False, allow_patterns_overrides)
            finally:
                self.load_config.load_format = orig

        def _get_weights_iterator(self, source):
            hf_folder, hf_weights_files, use_st, index_file = self._prepare_weights(
                source.model_or_path, source.subfolder, source.revision, False, source.allow_patterns_overrides
            )
            if self._encoder_only_lm_prefixes is not None and use_st and hf_weights_files:
                hf_weights_files = filter_mm_encoder_only_safetensors_files(
                    hf_weights_files, hf_folder, index_file, self._encoder_only_lm_prefixes,
                    weights_mapper=self._encoder_only_weights_mapper,
                )
            if source.is_unused_weight is not None and use_st:
                hf_weights_files = filter_safetensors_files_by_weight_name(hf_weights_files, source.is_unused_weight)

            if self.counter_before_loading_weights == 0.0:
                self.counter_before_loading_weights = time.perf_counter()

            cfg = self._extra_cfg
            slab_mb = cfg.get("slab_size_mb") or cfg.get("arena_size_mb")
            xds_rank = cfg.get("xds_rank")
            xds_world = cfg.get("xds_world_size")
            # vLLM multiproc workers may omit LOCAL_RANK/LOCAL_WORLD_SIZE env vars;
            # fall back to vLLM's world group when neither extra config nor env specifies them.
            if xds_rank is None and not (os.environ.get("JUICEFS_XDS_RANK") or os.environ.get("LOCAL_RANK")):
                try:
                    from vllm.distributed.parallel_state import get_world_group
                    wg = get_world_group()
                    xds_rank = wg.local_rank
                    if xds_world is None and not (os.environ.get("JUICEFS_XDS_WORLD_SIZE") or os.environ.get("LOCAL_WORLD_SIZE")):
                        xds_world = wg.world_size
                except Exception:
                    pass
            stats: dict = {}

            def _gen():
                for name, tensor in juicefs_xds_weights_iterator(
                    hf_weights_files,
                    device=cfg.get("device"),
                    slab_size=(int(slab_mb) << 20) if slab_mb else None,
                    local_expert_ids=self.local_expert_ids,
                    is_unused_weight=source.is_unused_weight,
                    mount_point=cfg.get("mount_point"),
                    meta=cfg.get("meta_url"),
                    volume=cfg.get("volume_name"),
                    subdir=cfg.get("subdir"),
                    xds_service=cfg.get("xds_service"),
                    xds_cache_size=cfg.get("xds_cache_size"),
                    xds_queue_depth=cfg.get("xds_queue_depth"),
                    xds_rank=xds_rank,
                    xds_world_size=xds_world,
                    open_cache=cfg.get("open_cache"),
                    cache_dir=cfg.get("cache_dir"),
                    cache_size=cfg.get("cache_size"),
                    stats=stats,
                ):
                    yield source.prefix + name, tensor
                LAST_LOAD_STATS.clear()
                LAST_LOAD_STATS.update(stats)
                logger.info(
                    "JuiceFS+xDS loaded %d tensors (%.2f GiB, %d batch/%d DMA) in %.2fs (%.2f GiB/s; DMA %.2f GiB/s)",
                    stats.get("num_tensors", 0), stats.get("total_weight_gib", 0.0),
                    stats.get("num_batch_calls", 0), stats.get("num_dma_calls", 0),
                    stats.get("elapsed_s", 0.0), stats.get("effective_gib_per_s", 0.0),
                    stats.get("dma_gib_per_s", 0.0),
                )

            return _gen()

    _PLUGIN_REGISTERED = True
    logger.info("Registered JuiceFS xDS vLLM plugin (--load-format juicefs_xds)")
