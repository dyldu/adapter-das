// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Test graph user-object ownership without allocating any GPU resources.
#include <cassert>
#include <cstdint>
#include <vector>
#include "../../hcu_adapter/kernels/int8_scaled_mm_cpp.cpp"

struct MockOwner { void* data; hipHostFn_t destroy; };
std::vector<MockOwner*> owners;
extern "C" hipError_t hipUserObjectCreate(hipUserObject_t* result, void* data,
    hipHostFn_t destroy, unsigned int, unsigned int) {
    auto* owner = new MockOwner{data, destroy};
    *result = reinterpret_cast<hipUserObject_t>(owner);
    return hipSuccess;
}
extern "C" hipError_t hipGraphRetainUserObject(hipGraph_t, hipUserObject_t object,
    unsigned int, unsigned int) {
    owners.push_back(reinterpret_cast<MockOwner*>(object));
    return hipSuccess;
}
extern "C" hipError_t hipUserObjectRelease(hipUserObject_t object, unsigned int) {
    auto* owner = reinterpret_cast<MockOwner*>(object);
    owner->destroy(owner->data);delete owner;return hipSuccess;
}
int main() {
    const StreamKey stream{0, true, 7};
    auto graph = reinterpret_cast<hipGraph_t>(uintptr_t(0x1000));
    auto handle = reinterpret_cast<Handle*>(uintptr_t(0x2000));
    // Seed an existing serial PIECEWISE group retained by an older graph exec.
    auto token = std::make_shared<CaptureHandle>();
    token->handle = handle;
    token->last_graph = graph;
    token->last_capture_id = 100;
    const CaptureKey key{0, true, 1, stream};
    captures[key] = token;
    assert(capture_handle(0, 100, graph, stream, 1) == handle);
    assert(owners.empty()); // Same capture must not attach twice per GEMM.
    // A new capture can reuse the raw graph address after instantiate/destroy.
    assert(capture_handle(0, 101, graph, stream, 1) == handle);
    assert(owners.size() == 1);
    assert(capture_handle(0, 101, graph, stream, 1) == handle);
    assert(owners.size() == 1);
    std::weak_ptr<CaptureHandle> weak = token;
    token.reset();
    assert(!weak.expired()); // New graph/exec owns the handle after old exec dies.
    for (auto* owner : owners) {owner->destroy(owner->data);delete owner;}
    owners.clear();assert(weak.expired());captures.clear();
}
