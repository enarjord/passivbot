"""Optional GPU runtime selection; CPU entry points do not import torch."""

from __future__ import annotations

import re
import time


def gpu_vendor(torch_module=None) -> str:
    """Return the runtime accelerator vendor: 'apple', 'amd', 'nvidia' or 'none'."""

    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            return "none"
    mps = getattr(getattr(torch_module, "backends", None), "mps", None)
    mps_available = getattr(mps, "is_available", None)
    if mps_available is not None and mps_available():
        return "apple"
    cuda = getattr(torch_module, "cuda", None)
    cuda_available = getattr(cuda, "is_available", None)
    if cuda_available is None or not cuda_available():
        return "none"
    return "amd" if getattr(getattr(torch_module, "version", None), "hip", None) else "nvidia"


def gpu_close_sizing_vendor() -> str:
    """Identify the physical replay vendor, including the CUDA shader compiler."""
    vendor = gpu_vendor()
    if vendor == "nvidia":
        import cupy
        from optimization.gpu.cuda_kernel import shader_vendor

        if shader_vendor(cupy) == "hip":
            return "amd"
    return vendor


def gpu_device(torch_module=None) -> str:
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            torch_module = None
    vendor = gpu_vendor(torch_module) if torch_module is not None else "none"
    if vendor == "apple":
        return "mps"
    if vendor in {"amd", "nvidia"}:
        return "cuda"
    rocm_detail = (
        " PyTorch was built for ROCm but reports no available GPU."
        if getattr(getattr(torch_module, "version", None), "hip", None)
        else ""
    )
    raise RuntimeError(
        f"GPU optimization requires an available accelerator (Apple MPS, "
        f"NVIDIA CUDA or AMD ROCm).{rocm_detail} "
        "Use optimize.backend='pymoo' for CPU optimization"
    )


def wait_for_cuda_stream() -> None:
    """Yield host CPU time during long waits for the current CUDA stream."""
    import torch

    if gpu_device(torch) != "cuda":
        return
    completed = torch.cuda.Event()
    completed.record()
    # Avoid a host wake-up for very short commands. Poll slowly thereafter so
    # Python can handle signals while the caller waits for safe buffer reuse.
    active_until = time.perf_counter() + 0.0015
    while not completed.query():
        if time.perf_counter() >= active_until:
            time.sleep(0.0005)


def synchronize() -> None:
    import torch

    if gpu_device(torch) == "mps":
        torch.mps.synchronize()
    else:
        wait_for_cuda_stream()
        # Preserve this helper's device-wide contract, including other streams.
        torch.cuda.synchronize()


def specialize_coin_capacity(source: str, capacity: int) -> str:
    """Size private arrays without changing the Rust-owned shader expressions."""
    declarations = list(re.finditer(
        r"\bconstant\s+int\s+MAX_COINS\s*=\s*(\d+)\s*;", source
    ))
    if len(declarations) != 1:
        raise ValueError("GPU coin specialization requires one MAX_COINS declaration")
    declaration = declarations[0]
    if type(capacity) is not int or not 1 <= capacity <= int(declaration[1]):
        raise ValueError("GPU coin capacity must fit the shader's MAX_COINS limit")
    return source[:declaration.start(1)] + str(capacity) + source[declaration.end(1):]


def compile_shader(source: str, *, cuda_coin_capacity: int | None = None,
                   mps_coin_capacity: int | None = None):
    import torch

    if gpu_device(torch) == "mps":
        if mps_coin_capacity is not None:
            source = specialize_coin_capacity(source, mps_coin_capacity)
        return torch.mps.compile_shader(source)
    from optimization.gpu.cuda_kernel import CudaShaderLibrary

    return CudaShaderLibrary(source, coin_capacity=cuda_coin_capacity)


def checkpoint_runtime(torch_module) -> dict:
    """Keep existing MPS checkpoints stable and distinguish CUDA numerical state."""
    if gpu_device(torch_module) == "mps":
        return {}
    import cupy

    return {
        "cuda_runtime": {
            "kernel_contract": 1,
            "torch": str(torch_module.__version__),
            "cupy": str(cupy.__version__),
            "compute_capability": list(torch_module.cuda.get_device_capability()),
        }
    }
