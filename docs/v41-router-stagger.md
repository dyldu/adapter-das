# Deterministic BF16 router projection

This kernel replaces BF16 -> FP32 GateLinear GEMM only. The native
weight loading remains in its original owner. The companion Plugin can bind
the separately qualified fused Top-6 provider described below.
The K traversal matches the qualified native Tensile stagger order: 128 BF16
values of offset per 64-expert block. The tiled loop has masked generic row
loads and writes; it does not encode request batch, prompt length or generation
length. Model dimensions are 5120 hidden / 384 experts. Qualified inputs are
contiguous BF16 on gfx938, inference without autocast; M0..4 or even M32..64.
Other rows, dimensions, layouts, dtypes and devices retain the native consumer.

The conservative admission is based on an exhaustive M1..64 survey, not a
single target shape. Some native shapes choose GSU8 atomic accumulation, whose
partial-tie order cannot be reproduced by a deterministic serial projection.
The wider proposal failed M14/18/24 tie IDs and remains rejected. Byte tests
also found native differences at M6/12/14/18/24/43. Those rows all fall back under
the new contract. No exceptional-shape lookup list is used in production.

Original operator gates require exact native routing IDs/order, routing weights
rtol1e-5/atol1e-6, independently sampled FP64 logits rtol1e-4/atol1e-5 and L2<=5e-6,
and deterministic changing-input/weight/bias/mask graph replays. The new admitted
126-case gate adds native-logit byte identity. Maintained tests cover every
admitted row including zero, repeated live weight changes and input immutability.

Checkpoint consumer validation additionally compares logits byte for byte to
native and retains FP64 error diagnostics. At amplitude8, native checkpoint
logits can themselves exceed the normalized-fixture absolute FP64 tolerance;
this is not reported as native passing that criterion. The immutable initial
failure and native-only control remain beside the corrected consumer fixture.
The original 126-scenario precision gate keeps its tolerances unchanged.

No new production environment variable or service flag is introduced. Whole
model promotion still needs full164 HumanEval >=156, zero failed / truncated /
invalid requests, eight-rank trace activation and no-profiler serving results.

## Review corrections: projection order and fused Top-6

The proposed M-dependent Split-K projection is withdrawn from the production
provider. With cancellation, changing from ten K partitions at M1 to eight at
M32 can change the sixth expert even for identical token/weight values. Fixed
reduction order within one bucket does not prove native routing equivalence.
`project` and `supported` retain the previously qualified staggered native
order and row domain above; other rows must use the caller's saved native path.
The native-byte comparison and changing-input Graph tests remain mandatory.

`fused_topk_bias_384_triton` separately handles contiguous 384-expert Top-6
scores on gfx938. Its sqrtsoftplus follows Core's FP32 expression
`sqrt(x if x > 20 else log(1 + exp(x)))`, including rounding the addition to
one. A log1p/Kahan rewrite preserves tiny negative-logit scores that Core rounds
to zero and can therefore change both selected IDs and normalized weights.
Equal scores select lower expert IDs. Padding, correction/vision bias, index
dtype, renormalization and routed scaling remain explicit provider arguments.
The companion Plugin owns admission and exact native fallback; the provider
does not install a process-global Core wrapper.

## TRA-121 review synchronization (2026-12-11)

The fused provider admits FP32 logits with `sqrtsoftplus` only. Sigmoid, BF16
and FP16 logits use the caller's native fallback. Selection sanitizes NaN
scores/biases and tracks already selected experts separately, ensuring six
unique expert IDs even when all remaining candidates equal negative infinity.
The qualified projection traversal and row domain above are unchanged.

Source: `d794ff7fe0fcf3babfecd7b4797b8da98eb23860`. CPU contracts: 39 passed,
65 device cases skipped. Ten executions of the production Triton kernel in
CPU interpreter mode matched an independent reference for FP32 underflow,
NaN, negative-infinite bias, vision/padding and both renormalization modes.
Interpreter results do not establish gfx938, Graph or model qualification.
