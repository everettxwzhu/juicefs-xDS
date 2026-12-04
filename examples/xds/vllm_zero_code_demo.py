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

"""Zero-code-change vLLM example using JuiceFS xDS via ``--load-format juicefs_xds``.

Notice this script does NOT import ``juicefs`` at all: vLLM auto-discovers the
``juicefs_xds`` loader plugin via the ``vllm.general_plugins`` entry point.

Example:
    JUICEFS_XDS_META=sqlite3:///path/to/meta.db JUICEFS_XDS_SERVICE=jfs_xds \\
    python examples/xds/vllm_zero_code_demo.py --model /mnt/jfs/Qwen3-VL-8B-Instruct
"""

import argparse
import time
from vllm import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser(description="Zero-code vLLM + JuiceFS xDS demo")
    p.add_argument("--model", required=True, help="Model directory on a JuiceFS FUSE mount")
    p.add_argument("--load-format", default="juicefs_xds", choices=["juicefs_xds", "safetensors"])
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--prompt", default="Explain PCIe P2P DMA in one concise sentence.")
    args = p.parse_args()

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        load_format=args.load_format,
        dtype="auto",
        max_model_len=args.max_model_len,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    print(f"LLM initialized with load_format={args.load_format!r} in {time.perf_counter() - t0:.2f}s")
    out = llm.generate([args.prompt], SamplingParams(temperature=0.0, max_tokens=64))
    print("Output:", out[0].outputs[0].text.strip())


if __name__ == "__main__":
    main()
