# Native INT8 HIP GEMM review corrections

The private Python provider is named `int8_hip_gemm_cpp` so its import cannot
collide with a compiled library of the same basename. The wheel includes its
`.hip` source for on-demand compilation.

Vector output stores require actual 16-byte pointer alignment and fall back to
scalar stores for unaligned rows or tails. Grid arithmetic uses 64-bit
intermediates; both Python admission and the C entry reject tile offsets that
exceed the kernel's 32-bit indexing contract. Launch errors propagate to the
caller after admission. Markov and hipBLASLt capture ownership remain in the
separate v3.1 PR.

Source: applicable portions of `0abba81647979711ea5adabb2bb4c3f3de6402c7`.
On 2026-12-11, bridge/packaging regressions passed 66 cases, including building
and inspecting an actual wheel; five device cases were skipped. DTK hipcc
compiled all 14 gfx938 kernel variants. No device launch, Graph replay, model
accuracy or performance qualification is claimed for this revision.
