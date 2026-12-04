from .juicefs import Client, DeviceBuffer
from .safetensors import (
    XDSSafeOpen,
    XDSSafeSlice,
    disable_safetensors_xds,
    enable_safetensors_xds,
    iter_safetensors_device,
    load_safetensors_device,
    use_safetensors_xds,
)
from .xds_runtime import (
    DeviceArena,
    resolve_client_and_path,
    resolve_jfs_path,
    shutdown_xds_runtime,
)


def __getattr__(name):
    if name == "JuiceFSXDSStorageReader":
        from .dcp import JuiceFSXDSStorageReader
        return JuiceFSXDSStorageReader
    if name in ("register_vllm_plugin", "juicefs_xds_weights_iterator"):
        from . import vllm_loader
        return getattr(vllm_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
