"""Forward-only fused RMSNorm for contiguous CUDA tensors."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, 0).to(tl.float32)
    w = tl.load(W + col, col < N, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    tl.store(Y + row * N + col, x * inv * w, col < N)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize the last dimension, accumulate in fp32 and return x's dtype."""
    if not x.is_cuda or not weight.is_cuda or x.device != weight.device:
        raise ValueError("x and weight must be on the same CUDA device")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("supported dtypes are float16 and float32")
    if x.dtype != weight.dtype or not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("x and weight must have the same dtype and be contiguous")
    if x.ndim < 1 or x.shape[-1] == 0 or weight.shape != (x.shape[-1],):
        raise ValueError("weight must match a nonempty final dimension")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    n = x.shape[-1]
    if n > 16384:
        raise ValueError("hidden dimension above 16384 is not supported")
    out = torch.empty_like(x)
    rows = x.numel() // n
    if rows:
        block = triton.next_power_of_2(n)
        _rmsnorm[(rows,)](x, weight, out, n, eps, block, num_warps=4 if block <= 2048 else 8)
    return out


def reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
