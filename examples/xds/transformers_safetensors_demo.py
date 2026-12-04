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

"""1-line opt-in JuiceFS xDS acceleration for safetensors / transformers / diffusers.

Example:
    JUICEFS_XDS_META=sqlite3:///path/to/meta.db JUICEFS_XDS_SERVICE=jfs_xds \\
    python examples/xds/transformers_safetensors_demo.py --file /mnt/jfs/model/model.safetensors
"""

import argparse
import time
import juicefs
from safetensors import safe_open
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser(description="1-line safetensors / transformers xDS demo")
    p.add_argument("--file", required=True, help="Safetensors file path on a JuiceFS FUSE mount")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    # 1 line opt-in: GPU device calls use xDS automatically; pass target_device to redirect CPU calls too.
    with juicefs.use_safetensors_xds(target_device=args.device):
        t0 = time.perf_counter()
        sd = load_file(args.file, device=args.device)
        dt = time.perf_counter() - t0
        total_gib = sum(t.numel() * t.element_size() for t in sd.values()) / (1024 ** 3)
        print(f"load_file: {len(sd)} tensors ({total_gib:.2f} GiB) -> {args.device} in {dt:.3f}s ({total_gib/dt:.2f} GiB/s)")

        with safe_open(args.file, framework="pt", device="cpu") as f:
            first_key = f.keys()[0]
            sl = f.get_slice(first_key)
            sub = sl[:1] if len(sl.get_shape()) > 0 else sl[...]
            print(f"safe_open.get_slice({first_key!r}): shape={sl.get_shape()} dtype={sl.get_dtype()} -> sub on {sub.device}")


if __name__ == "__main__":
    main()
