import torch

def get_device():
    """
    Return the best available device: NPU (Ascend), CUDA (GPU), or CPU.
    Prefer NPU only when torch_npu is installed **and** an NPU is available.
    """
    try:
        import torch_npu  # noqa: F401
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu")
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def empty_cache(device=None):
    """
    Empty the cache for the given device (NPU or CUDA). Safe to call on CPU.
    """
    if device is None:
        device = get_device()
    try:
        if device.type == "cuda" and hasattr(torch.cuda, "empty_cache"):
            torch.cuda.empty_cache()
        elif device.type == "npu" and hasattr(torch, "npu") and hasattr(torch.npu, "empty_cache"):
            torch.npu.empty_cache()
    except Exception:
        pass
