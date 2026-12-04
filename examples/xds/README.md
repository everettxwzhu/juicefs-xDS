# JuiceFS xDS GPU P2P DMA Examples

Install the JuiceFS Python SDK into your Python / Conda environment once (this registers the `vllm.general_plugins` entry point automatically):

```bash
pip install -e sdk/python/juicefs --no-build-isolation --no-deps
```

Set the JuiceFS metadata URL and xDS service name in your environment (mount point and volume name are auto-detected from `/proc/mounts` and `<mount>/.config`):

```bash
export JUICEFS_XDS_META="sqlite3:///path/to/meta.db"
export JUICEFS_XDS_SERVICE="jfs_xds"
```

## 1. vLLM / SGLang Inference — **0 lines of user code**

```bash
vllm serve /mnt/jfs/Qwen3-VL-8B-Instruct --load-format juicefs_xds
```

Or in Python (see [`vllm_zero_code_demo.py`](vllm_zero_code_demo.py) — notice it never even imports `juicefs`):

```python
from vllm import LLM
llm = LLM(model="/mnt/jfs/Qwen3-VL-8B-Instruct", load_format="juicefs_xds")
```

## 2. `transformers` / `diffusers` / `safetensors` — **1 line opt-in**

See [`transformers_safetensors_demo.py`](transformers_safetensors_demo.py):

```python
import juicefs
juicefs.enable_safetensors_xds(target_device="cuda:0")  # redirects device="cpu" calls too

from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("/mnt/jfs/Qwen3-VL-8B-Instruct", device_map="cuda:0")
```

Omit `target_device` if you only want calls that explicitly pass a GPU `device` (e.g. `load_file(path, device="cuda:0")`) to use xDS while leaving CPU calls untouched.

## 3. PyTorch Distributed Checkpoint (`torch.distributed.checkpoint`) — **1 line replacement**

See [`dcp_resume_demo.py`](dcp_resume_demo.py):

```python
import torch.distributed.checkpoint as dcp
from juicefs.dcp import JuiceFSXDSStorageReader

# Replaces: dcp.FileSystemReader("/mnt/jfs/ckpt_step1000")
dcp.load(state_dict, storage_reader=JuiceFSXDSStorageReader("/mnt/jfs/ckpt_step1000"))
```
