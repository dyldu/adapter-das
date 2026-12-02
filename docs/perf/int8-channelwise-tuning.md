# INT8 channelwise GEMM tuning

The gfx938 INT8 scaled-MM bridge uses a zero-workspace hipBLASLt provider for
contiguous INT8 `A[M,K]` and `W[N,K]`, FP32 token/channel scales, and BF16 output
without bias. Runtime dimensions and masked tails determine vendor admission;
there is no batch-size, model-width, or CU-count whitelist. Other contracts use
the official provider.

Serving does not time algorithms. On its first eager call for a shape it reads
a previously tuned solution name or uses the vendor's default heuristic.
An unseen shape during graph capture uses the official provider; a subsequent
eager call can prepare it. Handles and descriptors are private to each device
and host thread, and graph replay always reads the current inputs and scales.

To tune, call the provider in an independent process, before starting distributed
serving, using representative shapes and the same GPU and DTK installation:

```python
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

# a: INT8 [M,K], w: INT8 [N,K], sa: FP32 [M,1], sw: FP32 [N,1], all on one GPU.
output = try_scaled_mm(a, w, sa, sw, tune=True)
assert output is not None
```

Tuning enumerates the installed deterministic channelwise algorithm family,
compares median graph timings, and requires at least a 5% gain over the initial
heuristic to replace it. It is rejected during capture or initialized distributed
execution. Cached solution names live below
`~/.cache/hcu_adapter/int8_lt/<source-and-vendor-signature>/plans/<arch>_<CU>/`.
Each name is re-admitted through the installed library's current heuristic list;
unknown names fall back to its default. Only explicit offline tuning writes
these files. No tensor, device scratch, or opaque vendor algorithm is persisted.

The C ABI helper compiles against `/opt/dtk` with a host C++17 compiler outside
graph capture. If the toolchain or build cache is unavailable, the bridge uses
the official provider. Execution errors after admission propagate to the caller.
