# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Native H5120 RMS/BF16-storage/token-FP8 fusion for qualified consumers.

The RMS reduction follows the same native vectorized HIP sequence as the
INT8 fusion. FP8 follows the consumer's upstream or LightOp scaling contract.
The owning Plugin qualifies outputs against its live native operators.
"""
from functools import lru_cache

from torch.utils.cpp_extension import load_inline


SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Float8_e4m3fn.h>
#include <hipcub/hipcub.hpp>
#include <cmath>
#include <tuple>

using BF16 = c10::BFloat16;
using FP8 = c10::Float8_e4m3fn;
struct alignas(16) BF16x8 { BF16 value[8]; };

template<int Threads, bool LightOp>
__global__ __launch_bounds__(1024) void rms_token_fp8_kernel(
    const BF16* __restrict__ x, const BF16* __restrict__ w,
    BF16* __restrict__ y, FP8* __restrict__ q,
    float* __restrict__ scales, float eps) {
    constexpr int Hidden=5120;
    const int64_t offset=int64_t(blockIdx.x)*Hidden;
    constexpr int Chunks=(Hidden/8+Threads-1)/Threads;
    BF16x8 src[Chunks], weight[Chunks], rounded[Chunks];
    float sum=0.f;
    #pragma unroll
    for(int part=0;part<Chunks;++part) {
        const int col=(threadIdx.x+part*Threads)*8;
        if(col<Hidden) {
            src[part]=*reinterpret_cast<const BF16x8*>(x+offset+col);
            weight[part]=*reinterpret_cast<const BF16x8*>(w+col);
            #pragma unroll
            for(int j=0;j<8;++j) {
                float v=float(src[part].value[j]);
                sum+=v*v;
            }
        }
    }
    using Reduce=hipcub::BlockReduce<float,1024>;
    __shared__ typename Reduce::TempStorage sum_temp;
    __shared__ typename Reduce::TempStorage max_temp;
    __shared__ float inverse_rms, scale, inverse_scale;
    sum=Reduce(sum_temp).Reduce(sum,hipcub::Sum{},Threads);
    if(threadIdx.x==0)inverse_rms=rsqrtf(sum/Hidden+eps);
    __syncthreads();
    float local_max=0.f;
    #pragma unroll
    for(int part=0;part<Chunks;++part) {
        const int col=(threadIdx.x+part*Threads)*8;
        if(col<Hidden) {
            #pragma unroll
            for(int j=0;j<8;++j) {
                const float normalized=float(src[part].value[j])*inverse_rms*float(weight[part].value[j]);
                rounded[part].value[j].x=__bfloat16_as_ushort(__float2bfloat16(normalized));
                local_max=fmaxf(local_max,fabsf(float(rounded[part].value[j])));
            }
            *reinterpret_cast<BF16x8*>(y+offset+col)=rounded[part];
        }
    }
    float maximum=Reduce(max_temp).Reduce(local_max,hipcub::Max{},Threads);
    if(threadIdx.x==0) {
        scale=__fdiv_rn(maximum,448.f);
        if constexpr(!LightOp)scale=fmaxf(scale,1.f/(448.f*512.f));
        inverse_scale=__fdiv_rn(448.f,maximum==0.f?1.f:maximum);
        scales[blockIdx.x]=scale;
    }
    __syncthreads();
    #pragma unroll
    for(int part=0;part<Chunks;++part) {
        const int col=(threadIdx.x+part*Threads)*8;
        if(col<Hidden) {
            #pragma unroll
            for(int j=0;j<8;++j) {
                const float value=float(rounded[part].value[j]);
                const float divided=LightOp?value*inverse_scale:__fdiv_rn(value,scale);
                float clipped=fmaxf(-448.f,fminf(divided,448.f));
                if constexpr(LightOp) {
                    if(std::isnan(divided))clipped=divided;
                }
                q[offset+col+j]=FP8(clipped);
            }
        }
    }
}

std::tuple<torch::Tensor,torch::Tensor,torch::Tensor>
apply(torch::Tensor x,torch::Tensor weight,double epsilon,bool lightop) {
    TORCH_CHECK(x.is_cuda() && weight.device()==x.device());
    TORCH_CHECK(x.scalar_type()==torch::kBFloat16 && weight.scalar_type()==torch::kBFloat16);
    TORCH_CHECK(x.dim()==2 && x.size(1)==5120 && x.size(0)>0);
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && weight.sizes()==torch::IntArrayRef({5120}));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr())%16==0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr())%16==0);
    TORCH_CHECK(std::isfinite(epsilon) && epsilon>=0.);
    const at::cuda::OptionalCUDAGuard guard(device_of(x));
    TORCH_CHECK(x.size(0)<=at::cuda::getCurrentDeviceProperties()->maxGridSize[0]);
    auto y=torch::empty_like(x);
    auto q=torch::empty_like(x,x.options().dtype(torch::kFloat8_e4m3fn));
    auto scales=torch::empty({x.size(0),1},x.options().dtype(torch::kFloat32));
    auto stream=at::cuda::getCurrentCUDAStream().stream();
    if(x.size(0)<256) {
        if(lightop) {
          rms_token_fp8_kernel<640,true><<<x.size(0),640,0,stream>>>(
            x.data_ptr<BF16>(),weight.data_ptr<BF16>(),y.data_ptr<BF16>(),q.data_ptr<FP8>(),scales.data_ptr<float>(),float(epsilon));
        } else {
          rms_token_fp8_kernel<640,false><<<x.size(0),640,0,stream>>>(
            x.data_ptr<BF16>(),weight.data_ptr<BF16>(),y.data_ptr<BF16>(),q.data_ptr<FP8>(),scales.data_ptr<float>(),float(epsilon));
        }
    } else {
        if(lightop) {
          rms_token_fp8_kernel<256,true><<<x.size(0),256,0,stream>>>(
            x.data_ptr<BF16>(),weight.data_ptr<BF16>(),y.data_ptr<BF16>(),q.data_ptr<FP8>(),scales.data_ptr<float>(),float(epsilon));
        } else {
          rms_token_fp8_kernel<256,false><<<x.size(0),256,0,stream>>>(
            x.data_ptr<BF16>(),weight.data_ptr<BF16>(),y.data_ptr<BF16>(),q.data_ptr<FP8>(),scales.data_ptr<float>(),float(epsilon));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y,q,scales};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&apply);}
'''


@lru_cache(maxsize=1)
def module():
    return load_inline(name='hcu_rms_token_fp8_5120_v1', cpp_sources='',
                       cuda_sources=SOURCE, extra_cflags=['-O3'],
                       extra_cuda_cflags=['-O3'], verbose=True)
