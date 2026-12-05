"""Compile the repository's scalar Metal kernel dialect as CUDA C++.

Only address-space qualifiers, the grid index, and the few Metal vector operations
used by these kernels differ. Multi-coin private arrays may use a smaller validated
capacity, and the immutable ternary quantity-relation table uses signed bytes.
Native temporal replay uses bounded block-owned side state when it fits in shared
memory; its launch contract assigns a distinct slot to each candidate in the block.
The global side-state specialization uses each candidate's existing replay row.
Strategy expressions remain in the Rust-owned source.
CuPy compiles with NVRTC and shares PyTorch tensors and its current CUDA stream.
"""

from __future__ import annotations

import re
import numpy as np

_CUDA_LIMIT_STACK_SIZE = 0  # cudaLimitStackSize
CUDA_GLOBAL_REPLAY_SIDE_STATE = "PASSIVBOT_CUDA_GLOBAL_REPLAY_SIDE_STATE"

_CUDA_PREAMBLE = r"""
#include <cuda_runtime.h>
#define INFINITY __int_as_float(0x7f800000)
#define NAN __int_as_float(0x7fffffff)
using uint = unsigned int;
using ulong = unsigned long long;
using PBLong = long long;
template <typename T> __device__ inline T clamp(T v, T lo, T hi) {
    return min(max(v, lo), hi);
}
template <typename To, typename From> __device__ inline To as_type(From value) {
    static_assert(sizeof(To) == sizeof(From), "bitcast size mismatch");
    union { From from; To to; } bits;
    bits.from = value;
    return bits.to;
}
// The strict relation table is a signed byte on CUDA. Other tick windows
// retain int32 storage, and both views preserve absolute replay indexing.
struct PassivbotByteTickWindow {
    const signed char* values;
    int first_element;
    __device__ inline int operator[](int absolute_index) const {
        return values[absolute_index - first_element];
    }
};
struct alignas(8) PBFloat2 {
    float x, y;
    PBFloat2() = default;
    __device__ PBFloat2(float a, float b): x(a), y(b) {}
};
struct alignas(8) PBInt2 {
    int x, y;
    PBInt2() = default;
    __device__ PBInt2(int a, int b): x(a), y(b) {}
};
struct alignas(16) PBFloat3 {
    float x, y, z;
    PBFloat3() = default;
    __device__ PBFloat3(float a): x(a), y(a), z(a) {}
    __device__ PBFloat3(float a, float b, float c): x(a), y(b), z(c) {}
};
__device__ inline PBFloat3 operator+(PBFloat3 a, float b) {
    return PBFloat3(a.x+b, a.y+b, a.z+b);
}
__device__ inline PBFloat3 operator-(PBFloat3 a, PBFloat3 b) {
    return PBFloat3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__device__ inline PBFloat3 operator/(float a, PBFloat3 b) {
    return PBFloat3(a/b.x, a/b.y, a/b.z);
}
__device__ inline PBFloat3 clamp(PBFloat3 a, float lo, float hi) {
    return PBFloat3(clamp(a.x,lo,hi),clamp(a.y,lo,hi),clamp(a.z,lo,hi));
}
__device__ inline PBFloat3 fma(PBFloat3 a, PBFloat3 b, PBFloat3 c) {
    return PBFloat3(fmaf(a.x,b.x,c.x),fmaf(a.y,b.y,c.y),fmaf(a.z,b.z,c.z));
}
// At most two directional workspaces share a block. Keep their total within
// CUDA's portable 48 KiB static shared-memory limit; larger states stay private.
// gfx1030 corrupts fused replay metrics with two shared side slots. Keep the
// second slot private for HIP builds, including both fused strategy kernels.
#if defined(PASSIVBOT_HIP_PRIVATE_SECONDARY_REPLAY_SLOT)
constexpr bool PBShareSecondaryReplaySlot = false;
#else
constexpr bool PBShareSecondaryReplaySlot = true;
#endif
#ifndef PB_REPLAY_LANES
#define PB_REPLAY_LANES 1
#endif
template <typename T, int Slot,
          bool Shared = (sizeof(T) * PB_REPLAY_LANES <=
                         ((PB_REPLAY_LANES > 1 && !PBShareSecondaryReplaySlot) ? 48 : 24) * 1024
                         && (Slot == 0 || PBShareSecondaryReplaySlot))>
struct PBReplaySideStorage;
template <typename T, int Slot>
struct PBReplaySideStorage<T, Slot, true> {
    static_assert(Slot >= 0 && Slot < 2, "CUDA replay supports two directional slots");
    __device__ __forceinline__ T& get() {
#if PB_REPLAY_LANES == 1
        __shared__ T value;
        return value;
#else
        __shared__ T value[PB_REPLAY_LANES];
        return value[threadIdx.x];
#endif
    }
};
template <typename T, int Slot>
struct PBReplaySideStorage<T, Slot, false> {
    static_assert(Slot >= 0 && Slot < 2, "CUDA replay supports two directional slots");
    T value;
    __device__ __forceinline__ T& get() { return value; }
};

"""


def _shared_side_replay(source: str) -> bool:
    return bool(
        not _global_side_replay(source)
        and re.search(r"^#define\s+PASSIVBOT_HSL_FACTUAL_ONLY\s+1\s*$", source, re.M)
        and re.search(r"^#define\s+PASSIVBOT_(?:EMA|TM)_MULTICOIN_CHUNKED\s+1\s*$", source, re.M)
    )


def _global_side_replay(source: str) -> bool:
    if not re.search(rf"^#define[ \t]+{CUDA_GLOBAL_REPLAY_SIDE_STATE}[ \t]+1[ \t]*$", source, re.M):
        return False
    enabled = set(re.findall(r"^#define[ \t]+(PASSIVBOT_\w+)[ \t]+1[ \t]*$", source, re.M))
    temporal = {"PASSIVBOT_EMA_MULTICOIN_CHUNKED", "PASSIVBOT_TM_MULTICOIN_CHUNKED"}
    retained_history = {
        "PASSIVBOT_HSL_FACTS_ENABLED",
        "PASSIVBOT_HSL_NATIVE_CACHE_ENABLED",
        "PASSIVBOT_HSL_NATIVE_COIN_CACHE_ENABLED",
    }
    if (len(temporal & enabled) != 1 or "PASSIVBOT_HSL_FACTUAL_ONLY" not in enabled
            or retained_history & enabled):
        raise ValueError(
            "CUDA global side state requires one temporal forward-risk strategy without retained histories"
        )
    return True


def cuda_source(
    source: str, *, coin_capacity: int | None = None, shared_replay_state: bool = True
) -> str:
    """Lower only the explicitly supported scalar shader dialect."""
    shared = _shared_side_replay(source) and shared_replay_state
    if coin_capacity is not None:
        from optimization.gpu.runtime import specialize_coin_capacity

        source = specialize_coin_capacity(source, coin_capacity)
    for signature in re.findall(r"kernel\s+void\s+\w+\((.*?)\)\s*\{", source, re.S):
        for position, argument in enumerate(signature.split(",")):
            slot = re.search(r"\[\[buffer\((\d+)\)\]\]", argument)
            if slot is not None and int(slot[1]) != position:
                raise ValueError("CUDA shader buffers must follow positional argument order")
    source = re.sub(r"\s*\[\[buffer\(\d+\)\]\]", "", source)

    def lower_kernel_references(match):
        aliases = []

        def lower_reference(ref):
            type_name, name = ref.groups()
            pointer = f"passivbot_ref_{name}"
            aliases.append(f"const {type_name}& {name} = *{pointer};")
            return f"constant {type_name}* {pointer}"

        signature = re.sub(r"\bconstant\s+(\w+)\s*&\s*(\w+)", lower_reference, match[0])
        return signature + "\n" + "\n".join(aliases) if aliases else signature

    source = re.sub(r"kernel\s+void\s+\w+\(.*?\)\s*\{", lower_kernel_references, source, flags=re.S)
    source = source.replace("#include <metal_stdlib>", "")
    source = source.replace("using namespace metal;", "")
    source = re.sub(r"\blong\b", "PBLong", source)
    source = re.sub(r"\bconstant\s+(\w+)\s*\*", r"const \1*", source)
    # The multicoin input packer uses signed bytes for this ternary table.
    # Integer promotion preserves all strategy expressions and comparisons.
    source = re.sub(
        r"\bconst int\*\s+((?:window_)?touch_min_qty_relation)\b",
        r"const signed char* \1",
        source,
    )
    source = re.sub(
        r"\bPassivbotTickWindow\s+touch_min_qty_relation\b",
        "PassivbotByteTickWindow touch_min_qty_relation",
        source,
    )
    source = re.sub(r"\bconstant\b", "constexpr", source)
    source = re.sub(r"\b(?:device|thread)\s+", "", source)
    source = re.sub(r"\binline\b", "__device__ inline", source)
    source = re.sub(r"\bkernel\s+void\b", 'extern "C" __global__ void', source)
    for before, after in [("float2", "PBFloat2"), ("int2", "PBInt2"), ("float3", "PBFloat3")]:
        source = re.sub(r"\b" + before + r"\b", after, source)
    source, count = re.subn(
        r"uint\s+(\w+)\s*\[\[thread_position_in_grid\]\]\s*\)\s*\{",
        lambda m: "unsigned int passivbot_dispatch_count) {\n"
        + f"const uint {m[1]} = blockIdx.x * blockDim.x + threadIdx.x;\n"
        + f"if ({m[1]} >= passivbot_dispatch_count) return;\n",
        source,
    )
    if count == 0 or "[[" in source:
        raise ValueError("Unsupported GPU shader grid signature or Metal attribute")
    storage = (
        "#define PASSIVBOT_GPU_SIDE_STATE(TYPE, NAME, SLOT) "
        "PBReplaySideStorage<TYPE, SLOT> NAME##_storage; "
        "TYPE& NAME = NAME##_storage.get()\n"
        if shared else ""
    )
    return _CUDA_PREAMBLE + storage + source


def _hipify(code: str) -> str:
    """Rewrite CUDA-only constructs so hipRTC can compile them (AMD ROCm)."""
    code = code.replace("#include <cuda_runtime.h>", "#include <hip/hip_runtime.h>")
    code = code.replace("#include <cuda.h>", "#include <hip/hip_runtime.h>")
    # hipRTC already defines ulong (unsigned long); avoid the clash and keep
    # CUDA's 64-bit semantics under a distinct name.
    code = re.sub(r"^\s*using\s+ulong\s*=\s*unsigned\s+long\s+long\s*;\s*$", "", code, flags=re.M)
    code = re.sub(r"\bulong\b", "pb_ulong", code)
    return (
        "#define PASSIVBOT_HIP_PRIVATE_SECONDARY_REPLAY_SLOT 1\n"
        "using pb_ulong = unsigned long long;\n"
        + code
    )


def shader_vendor(cupy_module=None) -> str:
    """Detect the active GPU toolchain: 'hip' for AMD ROCm, 'cuda' for NVIDIA.

    Kept in one place so shader compilation, include rewriting and compiler
    flags never fork on vendor guesses scattered through the module.
    """

    runtime = getattr(getattr(cupy_module, "cuda", None), "runtime", None)
    is_hip = getattr(runtime, "is_hip", None)
    if is_hip is not None:
        return "hip" if is_hip else "cuda"
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return "cuda"
    if getattr(getattr(torch, "version", None), "hip", None):
        return "hip"
    return "cuda"


def _shader_compile_options(source: str, vendor: str) -> tuple[str, ...]:
    if vendor != "hip":
        return ("--std=c++17", "--fmad=false")
    # hipRTC rejects NVRTC's --fmad=false. Pin contraction separately from
    # optimization so the CUDA/Metal arithmetic contract remains unchanged.
    options = ("--std=c++17", "-ffp-contract=off", "-fno-unroll-loops")
    native = re.search(r"^#define\s+PASSIVBOT_HSL_FACTUAL_ONLY\s+1\s*$", source, re.M)
    temporal = re.search(
        r"^#define\s+PASSIVBOT_(?:EMA|TM)_MULTICOIN_CHUNKED\s+1\s*$", source, re.M,
    )
    if native and not temporal:
        # gfx1030: hipRTC's higher optimization levels miscompile whole-range
        # native replay with private side state (illegal access on its first
        # launch). Disabling unrolling alone is insufficient; -O1 fixes the
        # same upstream v9 shader, buffers and launch. Temporal replay uses a
        # different state layout and retains its existing optimization policy.
        options += ("-O1",)
    return options


class CudaShaderLibrary:
    def __init__(self, source: str, *, coin_capacity: int | None = None):
        import cupy

        self._cupy = cupy
        self._vendor = shader_vendor(cupy)
        self._shared_side_replay = _shared_side_replay(source)
        lanes = re.search(r"^#define PASSIVBOT_HIP_REPLAY_LANES (\d+)$", source, re.M)
        self._replay_lanes = int(lanes[1]) if lanes and self._vendor == "hip" else 1
        if self._replay_lanes not in (1, 4):
            raise ValueError("HIP replay supports one or four candidates per block")
        self._scalar_parameters = {}
        self._byte_parameters = {}
        for name, signature in re.findall(r"kernel\s+void\s+(\w+)\((.*?)\)\s*\{", source, re.S):
            self._byte_parameters[name] = {
                index for index, argument in enumerate(signature.split(","))
                if re.search(r"\bconstant\s+int\s*\*\s*(?:window_)?touch_min_qty_relation\b", argument)
            }
            self._scalar_parameters[name] = {
                index: match[1]
                for index, argument in enumerate(signature.split(","))
                if (match := re.search(r"\bconstant\s+(\w+)\s*&", argument))
            }
        code = cuda_source(source, coin_capacity=coin_capacity)
        self._module = cupy.RawModule(
            code=(
                f"#define PB_REPLAY_LANES {self._replay_lanes}\n" + _hipify(code)
                if self._vendor == "hip" else code
            ),
            options=_shader_compile_options(source, self._vendor),
        )
        self._module.compile()

    def pending_stack_bytes(self, name, device_index):
        """Estimate context backing still needed by the selected replay symbol."""
        device = self._cupy.cuda.Device(device_index)
        with device:
            local_bytes = int(self._module.get_function(name).attributes["local_size_bytes"])
            stack_bytes = int(self._cupy.cuda.runtime.deviceGetLimit(_CUDA_LIMIT_STACK_SIZE))
            if local_bytes <= stack_bytes:
                return 0
            attrs = device.attributes
            # The driver can expand local memory for all hardware thread slots
            # even for a width-one dispatch. The context retains previous growth.
            hardware_threads = attrs["MultiProcessorCount"] * attrs["MaxThreadsPerMultiProcessor"]
            return (local_bytes - stack_bytes) * hardware_threads

    def __getattr__(self, name: str):
        kernel = self._module.get_function(name)
        single_owner = self._shared_side_replay and kernel.attributes["shared_size_bytes"] > 0

        def launch(*args, threads, group_size=None):
            import torch

            count = int(threads if isinstance(threads, int) else threads[0])
            if not isinstance(threads, int) and tuple(threads[1:]) != (1, 1):
                raise ValueError("CUDA proxy only supports one-dimensional dispatch")
            if not 1 <= count <= np.iinfo(np.uint32).max:
                raise ValueError("CUDA dispatch must contain 1..2**32-1 threads")
            if group_size is not None and tuple(group_size[1:]) != (1, 1):
                raise ValueError("CUDA proxy only supports one-dimensional thread groups")
            block = 64 if group_size is None else int(group_size[0])
            if not 1 <= block <= 1024:
                raise ValueError("Invalid CUDA thread block size")
            if single_owner and block != self._replay_lanes:
                required = "one candidate" if self._replay_lanes == 1 else f"{self._replay_lanes} candidates"
                raise ValueError(f"CUDA shared replay state requires {required} per thread block")
            scalar_parameters = self._scalar_parameters.get(name, {})
            if scalar_parameters:
                device = next(
                    (arg.device for arg in args if isinstance(arg, torch.Tensor)),
                    torch.device("cuda"),
                )
                scalar_types = {
                    "int": torch.int32,
                    "uint": torch.uint32,
                    "ulong": torch.uint64,
                    "float": torch.float32,
                    "bool": torch.bool,
                }
                args = tuple(
                    (
                        torch.tensor(
                            [arg], device=device, dtype=scalar_types[scalar_parameters[index]]
                        )
                        if index in scalar_parameters and isinstance(arg, (int, float))
                        else arg
                    )
                    for index, arg in enumerate(args)
                )
            if not args or any(
                not isinstance(arg, torch.Tensor)
                or arg.device.type != "cuda"
                or not arg.is_contiguous()
                or arg.device != args[0].device
                for arg in args
            ):
                raise ValueError(
                    "CUDA kernel arguments must be contiguous tensors on one CUDA device"
                )
            if any(
                args[index].dtype != torch.int8
                for index in self._byte_parameters.get(name, ())
            ):
                raise ValueError("CUDA multicoin quantity relations must use signed int8 tensors")
            device = args[0].device
            with torch.cuda.device(device), self._cupy.cuda.Device(device.index):
                stream = self._cupy.cuda.ExternalStream(
                    torch.cuda.current_stream(device).cuda_stream
                )
                with stream:
                    arrays = tuple(self._cupy.from_dlpack(arg) for arg in args)
                    kernel(((count + block - 1) // block,), (block,), arrays + (np.uint32(count),))

        return launch
