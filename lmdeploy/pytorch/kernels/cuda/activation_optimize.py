# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl
from packaging import version

from .utils import get_device_props

TRITON_VERSION = version.parse(triton.__version__)

if TRITON_VERSION >= version.parse('3.0.0'):
    fast_expf = tl.math.exp
else:
    fast_expf = tl.math.fast_expf


@triton.jit
def _silu_and_mul_kernel(
    gateup_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Silu and mul kernel."""
    start_m_id = tl.program_id(0)
    start_n_id = tl.program_id(1)
    total_m = tl.num_programs(0)
    total_n = tl.num_programs(1)
    tl.store(out_ptr, start_m_id)
    tl.store(out_ptr + 1, start_n_id)
    tl.store(out_ptr + 2, total_m)
    tl.store(out_ptr + 3, total_n)
    tl.static_print(out_ptr)
    # tmp = tl.tensor([start_m_id, start_n_id, total_m, total_n])
    # tmp = tl.arange(1, 5)
    # tl.store(out_ptr + start_m_id * 25 + start_n_id * 5, tmp)

def silu_and_mul(gate_up: torch.Tensor, out: torch.Tensor = None):
    """Silu and mul."""
    assert gate_up.dim() == 2

    M = gate_up.size(0)
    N = gate_up.size(-1) // 2
    if out is None:
        out_shape = (M, N)
        out = gate_up.new_empty(out_shape)

    BLOCK_SIZE_N = triton.next_power_of_2(N)
    BLOCK_SIZE_N = min(BLOCK_SIZE_N, 512)
    num_warps = 4
    num_stages = 1

    props = get_device_props(gate_up.device.index)
    num_sm = props['multi_processor_count']
    warps_per_sm = props['warps_per_sm']
    grid_size0 = triton.cdiv(N, BLOCK_SIZE_N)
    grid_size1 = min(M, num_sm * warps_per_sm // num_warps)
    assert grid_size0 < 65536 and grid_size1 < 65536
    grid = (grid_size0, grid_size1)


    # 分成 
    BLOCK_SIZE_M = 4
    BLOCK_SIZE_N = 4
    grid = lambda META: (
        triton.cdiv(M, META['BLOCK_SIZE_M']),
        triton.cdiv(N, META['BLOCK_SIZE_N']),
    )

    _silu_and_mul_kernel[grid](gate_up,
                               out,
                               M,
                               N,
                               BLOCK_SIZE_M=BLOCK_SIZE_M,
                               BLOCK_SIZE_N=BLOCK_SIZE_N)

    return out
