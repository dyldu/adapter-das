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

## Nonzero-bias native parity (2026-12-14)

Core writes the selected FP32 biased score minus its selected correction/vision
bias. This rounded add/sub round trip can differ from the original score; the
fused provider now preserves it before the sequential Top-6 normalization sum.
Version 2 introduced this add/sub behavior. The current contract is
`TOPK_384_K6_CONTRACT_VERSION=3` and also covers square-root rounding.
The companion Plugin checks version 3 at binding and dispatch. Older Adapter
wheels retain native routing even with the feature switch enabled.

The reported -16/-14-logit, unit-bias case reproduced a 6.67572e-5 weight
difference before the fix and matches after it. On nmz30/gfx938 (64 CUs), all
44 provider cases pass; the new cases compare IDs and weights to the installed
`_moe_C.topk_softplus_sqrt`, cover int32/int64 and renormalization on/off, and
change logits/bias in HIP Graph replay. The native-order projection is unchanged.
These are operator results, not whole-model or serving-performance qualification.

## Exceptional correction-bias values

The native-comparison range uses finite effective ranking candidates and at
least six candidates strictly greater than -10000 in each valid row. Core's
legacy non-hash path clears each selected candidate to -10000; the provider
tracks selected experts separately. Structural admission checks metadata, not
candidate values, so this range is a numerical-parity boundary rather than an
additional runtime guard.

This distinction also matters for finite bias. With zero logits and
`bias=[0]*4+[-20000]*380`, the provider returns `[0,1,2,3,4,5]`; the installed
Core returns `[0,1,2,3,0,0]` because a cleared winner beats the remaining
candidates. A gfx938 native probe and scalar replay confirm the difference.
The regression locks in six unique IDs, finite weights and normalization for
this extreme finite case. We retain that uniqueness contract without claiming
that arbitrary finite bias magnitudes reproduce Core's sentinel behavior.

Non-finite bias likewise keeps
the provider's existing robustness policy: NaN candidates are excluded, selected
NaN/negative-infinite weights are sanitized, and expert IDs stay unique. This is
not native equivalence for a checkpoint containing NaN or infinite bias.

For example, on gfx938 with zero logits and only bias[0]=+inf, native produces a
NaN first weight, while the provider produces zero for that weight and, with
renormalization enabled, 1/5 for the five remaining weights. With all-NaN or
all-negative-infinite bias, native can repeat an expert and emit non-finite
weights; the provider emits six distinct IDs and zero weights. These exceptional
cases are robustness checks, not native-accuracy evidence or recovery of invalid
model parameters. Version 3 retains the finite-bias add/sub rounding behavior.
Non-finite bias remains outside the native parity range.

The extreme finite-bias case is included in the 45-case gfx938 provider suite, which passes. Native and scalar probes independently reproduce Core's repeated IDs; no operator arithmetic changed.

## Sixth-expert ties on gfx938

For the non-hash HIP kernel, the FP32 square root must match native `sqrtf`.
With five logits at 6, experts 5 and 6 at -1.1223828792572021 and
-1.1223827600479126, and the rest at -24, Core ties the two scores and
selects expert 5. The previous `tl.sqrt` selected expert 6. Version 3 uses
`tl.sqrt_rn`. It retains the rounded FP32 addition inside softplus, bias
round trip and ordered normalization. The native sentinel limits above still
apply. Both the projection and the selector decline unresolved negative views
because raw pointers expose the underlying values without the sign change.

In a gfx938 sweep with 16,384 adjacent FP32 pairs between -16 and 4, the
previous kernel differed from Core on 417 rows. The new kernel matched every
ID and weight in this sweep and four equally sized groups covering ordinary
bias, vision plus padding, no correction and equal scores. This constructed
sweep does not estimate the frequency of a changed route in a model.
The maintained test covers renormalization on and off and changed-input HIP
Graph replay against the installed native operator.
