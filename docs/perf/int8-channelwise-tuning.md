# INT8 channelwise GEMM tuning

The gfx938 INT8 scaled-MM bridge uses a zero-workspace hipBLASLt provider for
contiguous INT8 `A[M,K]` and `W[N,K]`, FP32 token/channel scales, and BF16 output
without bias. Runtime dimensions and masked tails determine vendor admission;
there is no batch-size, model-width, or CU-count whitelist. Other contracts use
the official provider.

On its first eager call for a shape, serving checks a local tuning plan, then
the defaults checked into the source tree, then the vendor's default heuristic.
The defaults are stored beside the INT8 provider and also included in the
adapter wheel. Use the updated adapter checkout with your usual vLLM launch
command to pick up the plans automatically.

The checked-in plans cover 630 shapes on gfx938 with 64 CUs and apply when the
installed hipBLASLt header and library match the validated DTK fingerprints.
Solution names from both sources must match a zero-workspace candidate in the
installed library's heuristic list.

Serving skips algorithm timing. An unseen shape during graph capture uses the
official provider. A subsequent eager call can prepare it. Handles and
descriptors are private to each device and host thread, and graph replay reads
the current inputs and scales.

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
execution. `tune=True` skips the shipped defaults so it can tune shapes without
a valid local plan. Existing compatible local plans remain reusable. Cached
solution names live below
`~/.cache/hcu_adapter/int8_lt/<source-and-vendor-signature>/plans/<arch>_<CU>/`.
Only explicit offline tuning writes these files. They contain solution names.

The C ABI helper compiles against `/opt/dtk` with a host C++17 compiler outside
graph capture. If the toolchain or build cache is unavailable, the bridge uses
the official provider. Execution errors after admission propagate to the caller.
