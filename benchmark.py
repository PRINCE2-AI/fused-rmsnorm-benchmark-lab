"""Correctness-first RMSNorm and device-copy benchmark."""
import csv
import json
import platform
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

from rmsnorm import reference, rmsnorm


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    torch.manual_seed(7)
    outdir = Path("results")
    outdir.mkdir(exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    metadata = {"gpu": props.name, "compute_capability": f"{props.major}.{props.minor}",
                "vram_bytes": props.total_memory, "torch": torch.__version__,
                "triton": triton.__version__, "cuda": torch.version.cuda,
                "python": platform.python_version(), "seed": 7,
                "warmup_ms": 100, "measurement_ms": 300}
    # Exercise masking and zero-valued inputs independently of the timing sweep.
    for width in (1, 3, 513, 16384):
        for dtype in (torch.float16, torch.float32):
            x = torch.zeros((3, width), device="cuda", dtype=dtype)
            weight = torch.ones(width, device="cuda", dtype=dtype)
            torch.testing.assert_close(rmsnorm(x, weight), reference(x, weight))
    (outdir / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = []
    for dtype in (torch.float32, torch.float16):
        for rows in (1, 32, 256, 1024, 4096):
            for width in (768, 1024, 4096, 8192):
                x = torch.randn((rows, width), device="cuda", dtype=dtype)
                w = torch.randn(width, device="cuda", dtype=dtype)
                expected, actual = reference(x, w), rmsnorm(x, w)
                tol = 5e-3 if dtype == torch.float16 else 2e-5
                torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
                err = (actual.float() - expected.float()).abs().max().item()
                triton_ms = do_bench(lambda: rmsnorm(x, w), warmup=100, rep=300, return_mode="median")
                torch_ms = do_bench(lambda: reference(x, w), warmup=100, rep=300, return_mode="median")
                # Minimum logical traffic, assuming one read each for x and w and one write for y.
                logical_bytes = (2 * x.numel() + w.numel()) * x.element_size()
                results.append({"dtype": str(dtype).replace("torch.", ""), "rows": rows, "width": width,
                                "triton_us": triton_ms * 1000, "torch_us": torch_ms * 1000,
                                "speedup": torch_ms / triton_ms, "logical_gb_s": logical_bytes / (triton_ms * 1e6),
                                "max_abs_error": err})
                print(results[-1], flush=True)
    with (outdir / "benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    # Measure an empirical device copy reference. This is not a hardware roofline.
    src = torch.randn(64 * 1024 * 1024, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    copy_ms = do_bench(lambda: dst.copy_(src), warmup=100, rep=300, return_mode="median")
    metadata["copy_gb_s"] = 2 * src.numel() * src.element_size() / (copy_ms * 1e6)
    metadata["copy_bytes_each_tensor"] = src.numel() * src.element_size()
    (outdir / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Device copy GB/s:", metadata["copy_gb_s"])


if __name__ == "__main__":
    main()
