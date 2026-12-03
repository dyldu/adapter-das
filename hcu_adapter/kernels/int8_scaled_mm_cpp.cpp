// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Framework-free, zero-workspace hipBLASLt token/channel GEMM.
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <unistd.h>

namespace {
void check(hipblasStatus_t status) {
    if(status!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLASLt failure");
}
void hip_check(hipError_t status) {
    if(status!=hipSuccess)throw std::runtime_error("HIP failure");
}
void save_plan(const std::string& filename,const std::string& solution) {
    // Tuning threads may concurrently publish the same geometry. Each writes
    // a fresh inode before atomically replacing the plan in the same directory.
    auto temporary=filename+".XXXXXX";
    const int fd=mkstemp(temporary.data());
    if(fd<0)return;
    auto* output=fdopen(fd,"w");
    if(!output) {
        close(fd);
        std::remove(temporary.c_str());
        return;
    }
    const bool written=std::fputs(solution.c_str(),output)>=0 && std::fputc('\n',output)!=EOF;
    const bool closed=std::fclose(output)==0;
    if(!written || !closed || std::rename(temporary.c_str(),filename.c_str())!=0)
        std::remove(temporary.c_str());
}
struct State {
    hipblasLtHandle_t handle=nullptr;
    hipblasLtMatmulDesc_t desc=nullptr;
    hipblasLtMatmulPreference_t pref=nullptr;
    std::array<hipblasLtMatrixLayout_t,4> layouts{};
    hipblasLtMatmulAlgo_t algo{};
    bool ready=false,rejected=false,tuned=false;
    State(int m,int n,int k) {
      try {
        check(hipblasLtCreate(&handle));
        check(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32I,HIP_R_32F));
        hipblasOperation_t ta=HIPBLAS_OP_T,tb=HIPBLAS_OP_N;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
        auto mode=HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        auto epilogue=HIPBLASLT_EPILOGUE_DEFAULT;
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_EPILOGUE,&epilogue,sizeof(epilogue)));
        check(hipblasLtMatrixLayoutCreate(&layouts[0],HIP_R_8I,k,n,k));
        check(hipblasLtMatrixLayoutCreate(&layouts[1],HIP_R_8I,k,m,k));
        check(hipblasLtMatrixLayoutCreate(&layouts[2],HIP_R_32I,n,m,n));
        check(hipblasLtMatrixLayoutCreate(&layouts[3],HIP_R_16BF,n,m,n));
        check(hipblasLtMatmulPreferenceCreate(&pref));
        size_t workspace=0;
        check(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));
      } catch(...) {release();throw;}
    }
    ~State() {release();}
    void release() {
        if(pref)hipblasLtMatmulPreferenceDestroy(pref);
        for(auto layout:layouts)if(layout)hipblasLtMatrixLayoutDestroy(layout);
        if(desc)hipblasLtMatmulDescDestroy(desc);
        if(handle)hipblasLtDestroy(handle);
    }
    void scales(const void* sa,const void* sw) {
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
        check(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sa,sizeof(sa)));
    }
    void run(const hipblasLtMatmulAlgo_t& selected,const void* a,const void* w,void* out,hipStream_t stream) {
        // This installed INT8 ABI consumes integer alpha/beta even with FP32
        // token/channel scale pointers. C is INT32 and D is BF16, as in LightOp.
        const int32_t alpha=1,beta=0;
        check(hipblasLtMatmul(handle,desc,&alpha,w,layouts[0],a,layouts[1],&beta,
            out,layouts[2],out,layouts[3],&selected,nullptr,0,stream));
    }
    void tune(const void* a,const void* w,void* out,hipStream_t stream,
              const std::string& filename,const char* bundled_solution,bool persist) {
        std::array<hipblasLtMatmulHeuristicResult_t,256> choices{};int count=0;
        const auto status=hipblasLtMatmulAlgoGetHeuristic(handle,desc,layouts[0],layouts[1],
            layouts[2],layouts[3],pref,choices.size(),choices.data(),&count);
        if(status==HIPBLAS_STATUS_NOT_SUPPORTED)return;
        check(status);
        if(std::getenv("HCU_INT8_LT_DEBUG"))std::fprintf(stderr,"int8 choices=%d first-state=%d workspace=%zu\n",count,count?choices[0].state:-1,count?choices[0].workspaceSize:0);
        if(count==0 || choices[0].state!=HIPBLAS_STATUS_SUCCESS || choices[0].workspaceSize)return;
        // Local and bundled plans both contain names. Re-admit each name
        // through the installed library's current zero-workspace candidates.
        auto select_named=[&](const char* name) {
            for(int i=0;i<count;++i) {
                auto& candidate=choices[i];
                if(candidate.state==HIPBLAS_STATUS_SUCCESS && !candidate.workspaceSize &&
                   hipblaslt_ext::getSolutionNameFromAlgo(handle,candidate.algo)==name) {
                    algo=candidate.algo;ready=true;return true;
                }
            }
            return false;
        };
        std::ifstream saved(filename);
        std::string saved_name;
        if(std::getline(saved,saved_name) && select_named(saved_name.c_str())) {
            tuned=true;
            return;
        }
        // Inference may create a plan but must never benchmark kernels on a
        // stream participating in distributed execution. Offline tuning is
        // explicitly requested by the caller and persists its selected name.
        if(!persist) {
            if(bundled_solution && select_named(bundled_solution))return;
            algo=choices[0].algo;ready=true;return;
        }
        hipEvent_t begin=nullptr,end=nullptr;
        hipStream_t tuning_stream=nullptr;
        try {
            hip_check(hipEventCreate(&begin));hip_check(hipEventCreate(&end));
            hip_check(hipStreamCreateWithFlags(&tuning_stream,hipStreamNonBlocking));
            hip_check(hipEventRecord(begin,stream));
            hip_check(hipStreamWaitEvent(tuning_stream,begin,0));
            auto time=[&](const hipblasLtMatmulAlgo_t& candidate) {
                hipGraph_t graph=nullptr;hipGraphExec_t executable=nullptr;
                bool capturing=false;
                try {
                    hip_check(hipStreamBeginCapture(tuning_stream,hipStreamCaptureModeThreadLocal));
                    capturing=true;
                    for(int i=0;i<16;++i)run(candidate,a,w,out,tuning_stream);
                    auto status=hipStreamEndCapture(tuning_stream,&graph);
                    capturing=false;
                    hip_check(status);
                    hip_check(hipGraphInstantiate(&executable,graph,nullptr,nullptr,0));
                    for(int i=0;i<3;++i)hip_check(hipGraphLaunch(executable,tuning_stream));
                std::array<float,3> times{};
                for(float& elapsed:times) {
                    hip_check(hipEventRecord(begin,tuning_stream));
                    hip_check(hipGraphLaunch(executable,tuning_stream));
                    hip_check(hipEventRecord(end,tuning_stream));hip_check(hipEventSynchronize(end));
                    hip_check(hipEventElapsedTime(&elapsed,begin,end));
                }
                    std::sort(times.begin(),times.end());
                    hipGraphExecDestroy(executable);hipGraphDestroy(graph);
                    return times[1];
                } catch(...) {
                    if(capturing)hipStreamEndCapture(tuning_stream,&graph);
                    if(executable)hipGraphExecDestroy(executable);
                    if(graph)hipGraphDestroy(graph);
                    throw;
                }
            };
            algo=choices[0].algo;float best=time(algo);const float original=best;
            for(int i=1;i<count;++i) {
                auto& candidate=choices[i];
                if(candidate.state!=HIPBLAS_STATUS_SUCCESS || candidate.workspaceSize)continue;
                const auto name=hipblaslt_ext::getSolutionNameFromAlgo(handle,candidate.algo);
                // Qualify the installed deterministic channelwise family, rather
                // than storing version-specific algorithm indices or one shape.
                if(name.find("Cijk_Alik_Bljk_I8BS_MT")!=0 ||
                   name.find("_bias_channelwise")==std::string::npos ||
                   (name.find("_GSU")!=std::string::npos && name.find("_GSU1_SU0_")==std::string::npos))continue;
                const float elapsed=time(candidate.algo);
                if(elapsed<best*.98f && elapsed<original*.95f) {best=elapsed;algo=candidate.algo;}
            }
            ready=true;tuned=true;
            if(!filename.empty())save_plan(filename,hipblaslt_ext::getSolutionNameFromAlgo(handle,algo));
        } catch(...) {
            if(tuning_stream)hipStreamDestroy(tuning_stream);
            if(begin)hipEventDestroy(begin);
            if(end)hipEventDestroy(end);
            throw;
        }
        hipStreamDestroy(tuning_stream);hipEventDestroy(begin);hipEventDestroy(end);
    }
};
// Descriptors own no tensors or device scratch. A separate cache for each host
// thread and device avoids descriptor mutation across concurrent host calls.
// Streams can share the host descriptor: matmul copies kernel parameters when
// enqueued, and there is no shared device workspace or cached tensor pointer.
using Key=std::tuple<int,int,int,int>;
thread_local std::map<Key,std::unique_ptr<State>> cache;
}

// 0=fallback without touching output; 1=executed; negative=execution failure.
extern "C" int hcu_int8_lt_run(int m,int n,int k,const void* a,const void* w,
        const void* sa,const void* sw,void* out,void* raw_stream,
        const char* cache_directory,const char* bundled_solution,int allow_tune) {
    try {
        int device;hip_check(hipGetDevice(&device));
        auto stream=static_cast<hipStream_t>(raw_stream);
        Key key{device,m,n,k};
        auto entry=cache.find(key);
        if(entry==cache.end()) {
            if(!allow_tune)return 0;
            entry=cache.emplace(key,std::make_unique<State>(m,n,k)).first;
        }
        State& state=*entry->second;state.scales(sa,sw);
        if(state.rejected)return 0;
        if(!state.ready || (allow_tune==2 && !state.tuned)) {
            if(!allow_tune)return 0;
            const std::string filename=cache_directory && *cache_directory ?
                std::string(cache_directory)+"/"+std::to_string(m)+"_"+
                std::to_string(n)+"_"+std::to_string(k)+".plan" : "";
            state.tune(a,w,out,stream,filename,bundled_solution,allow_tune==2);
            if(!state.ready) {state.rejected=true;return 0;}
        }
        state.run(state.algo,a,w,out,stream);return 1;
    } catch(...) {return -1;}
}

extern "C" int hcu_int8_lt_name(int device,int m,int n,int k,char* output,size_t size) {
    try {
        auto entry=cache.find(Key{device,m,n,k});
        if(entry==cache.end() || !entry->second->ready)return 0;
        State& state=*entry->second;
        auto name=hipblaslt_ext::getSolutionNameFromAlgo(state.handle,state.algo);
        if(name.size()+1>size)return -1;
        std::memcpy(output,name.c_str(),name.size()+1);return 1;
    } catch(...) {return -1;}
}
