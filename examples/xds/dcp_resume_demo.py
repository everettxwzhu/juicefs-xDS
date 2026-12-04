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

"""1-line PyTorch Distributed Checkpoint (DCP) resume accelerated by JuiceFS xDS P2P DMA.

Example:
    JUICEFS_XDS_META=sqlite3:///path/to/meta.db JUICEFS_XDS_SERVICE=jfs_xds \\
    python examples/xds/dcp_resume_demo.py --checkpoint-dir /mnt/jfs/ckpt_demo
"""

import argparse
import time
import torch
import torch.distributed.checkpoint as dcp
from juicefs.dcp import JuiceFSXDSStorageReader


def main():
    p = argparse.ArgumentParser(description="1-line PyTorch DCP resume via JuiceFS xDS")
    p.add_argument("--checkpoint-dir", required=True, help="Checkpoint dir on a JuiceFS FUSE mount")
    p.add_argument("--size-mb", type=int, default=256)
    args = p.parse_args()

    elems = (args.size_mb << 20) // 2
    saved = {"weight": torch.randn(elems, dtype=torch.bfloat16, device="cuda:0"), "step": 42}
    dcp.save(saved, checkpoint_id=args.checkpoint_dir)

    restored = {"weight": torch.empty_like(saved["weight"]), "step": 0}
    reader = JuiceFSXDSStorageReader(args.checkpoint_dir)  # 1-line replacement for FileSystemReader
    t0 = time.perf_counter()
    dcp.load(restored, storage_reader=reader)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    assert torch.equal(saved["weight"], restored["weight"]) and restored["step"] == 42
    print(f"DCP resume verified in {dt:.3f}s; stats={reader.last_stats}")


if __name__ == "__main__":
    main()
