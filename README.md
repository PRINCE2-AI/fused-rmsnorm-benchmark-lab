# Fused RMSNorm benchmark lab

Forward-only Triton RMSNorm compared with an explicit PyTorch FP32-accumulation reference. The benchmark validates each shape before timing, records median latency, estimates logical bandwidth, and measures a separate device-to-device copy reference.

## Run

Use a Linux CUDA notebook with PyTorch and Triton installed, for example one GPU in Kaggle's T4 x2 option. Run `python benchmark.py`. Output is written to `results/benchmark.csv` and `results/environment.json`. The notebook gives a self-contained Kaggle entry point.

The kernel supports contiguous float16/float32 inputs with a matching 1-D weight, positive epsilon, and hidden dimensions up to 16384. This is a forward-only experiment, not a training operator. Reductions accumulate in float32. BF16 is omitted because T4 lacks native BF16 compute.

The PyTorch baseline is an explicit sequence of operations, rather than a compiled or framework-native fused RMSNorm. Timings include Python invocation and output allocation for both implementations. The bandwidth calculation is a *logical minimum traffic estimate*, not measured DRAM throughput. The copy result is a device-specific reference, not an absolute hardware roofline. Warmups and compilation happen before measurements. Smaller cases may be launch-bound and do not reach the copy reference.

## Results

An interactive run on 18 December 2026 used one Kaggle Tesla T4, PyTorch 2.11.0+cu130 and Triton 3.6.0. All 40 timed combinations passed the reference tolerance. For FP16 with 1024 rows and hidden size 4096, median Triton latency was 75.54 µs versus 732.29 µs for the eager PyTorch reference (9.69x). Estimated logical bandwidth was 222.22 GB/s; the separate 256 MiB device-copy benchmark measured 231.60 GB/s. These are results of one session, not a general speedup against optimized fused implementations.

The [Kaggle notebook](https://www.kaggle.com/code/primce1/fused-rmsnorm-gpu-benchmark-lab) contains the full sweep and plot when a completed version is accessible. Timings are medians measured by `triton.testing.do_bench` after 100 ms warmup and 300 ms measurement per operator. Compiler and runtime versions, tolerance and the input dimensions affect the results.

## References

The row-wise masked reduction pattern follows the concepts in [Triton's LayerNorm tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html). Timing uses [Triton's do_bench](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html).

