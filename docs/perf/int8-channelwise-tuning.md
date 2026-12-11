# INT8 channelwise GEMM tuning

The gfx938 INT8 scaled-MM bridge uses a zero-workspace hipBLASLt provider for
contiguous INT8 `A[M,K]` and `W[N,K]`, FP32 token/channel scales, and BF16 output
without bias. Runtime dimensions and masked tails determine vendor admission;
there is no batch-size, model-width, or CU-count whitelist. Other contracts use
the official provider.

Serving does not time algorithms. On its first eager call for a shape it reads
a previously tuned solution name or uses the vendor's default heuristic.
An unseen shape during graph capture uses the official provider; a subsequent
eager call can prepare it. Eager handles and descriptors are private to each
device, host thread and stream. Eager warmup reserves up to four spare handles
per stream before capture starts. Capture can reuse a shape warmed on any
stream of the same device and host thread, including when capture introduces
an auxiliary stream that warmup did not use. Each graph and capture stream
receives its own spare; another graph or eager call never reuses that handle.
This matters because hipBLASLt stores split-K synchronization flags in its
handle, even for algorithms requesting zero caller workspace.

HIP graph user objects retain captured handles across graph instantiation,
pending launches and capturing-thread exit. Their callbacks return completed
handles to a device-local warm pool for subsequent eager preparation, without
HIP calls. The pool retains peak handle capacity until process shutdown; dispatch
does not destroy retired handles, because vendor destruction can synchronize
unrelated streams. Graph replay always reads the current inputs and scales. The cache
admits four explicit eager streams and 128 live captured handles per device and
host thread. Capture budget checks prune expired host weak references, so a new
capture with an available prewarmed spare can be admitted after graph retirement
without an intervening eager call. An event-confirmed completed eager slot can be re-keyed, retaining
its handles and descriptors while its graphs remain live. Failure to allocate
optional capture spares with `HIPBLAS_STATUS_ALLOC_FAILED` preserves the prepared
eager GEMM and partial reserve; other vendor/HIP errors still propagate. Default
streams remain available. Cold captures and captures
exceeding the budget use the official provider without allocating HIP resources
or querying algorithms during capture. Each graph handle adds the vendor's
handle allocation to device memory; it does not change the service's graph
buckets or memory-utilization setting.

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

## TRA-109 review synchronization (2026-12-11)

The Markov embedding gather uses the anchor tensor's actual row stride. The
single-step argmax entry validates device, dtype, contiguous quantized inputs,
scale shapes and the BF16 base-logit view before launching. Capture ownership
already keys retained user objects by both capture ID and graph handle; that
stronger lifetime contract is retained. Native custom HIP GEMM changes live in
the separate v4 PR.

Source: `0abba81647979711ea5adabb2bb4c3f3de6402c7` (applicable portions).
CPU capture/bridge regressions: 40 passed; 34 GPU cases skipped. The added
strided-anchor device regression needs gfx938 execution. These checks do not
requalify Graph replay, model accuracy or serving performance.
