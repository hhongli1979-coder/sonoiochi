/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "backend/kernel_compiler/cpu/cpu_nnacl_register.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "backend/kernel_compiler/cpu/cpu_nnacl_api.h"
#include "dnnl.hpp"

#define LOG_ERROR(content, ...) \
  printf("[ERROR] %s|%d|%s: " #content "\r\n", __FILE__, __LINE__, __func__, ##__VA_ARGS__)

namespace mindspore {
namespace kernel {
CPUNnaclRegister &CPUNnaclRegister::GetInstance() {
  static CPUNnaclRegister instance;
  return instance;
}

CPUNnaclRegister::CPUNnaclRegister() {
  auto isa = dnnl::get_effective_cpu_isa();
  switch (isa) {
    case dnnl::cpu_isa::avx512_core_amx:
    case dnnl::cpu_isa::avx512_core_bf16:
    case dnnl::cpu_isa::avx512_core_vnni:
    case dnnl::cpu_isa::avx512_core:
    case dnnl::cpu_isa::avx512_mic_4ops:
    case dnnl::cpu_isa::avx512_mic:
    case dnnl::cpu_isa::avx2:
    case dnnl::cpu_isa::avx2_vnni:
    case dnnl::cpu_isa::avx:
      isa_ = CpuIsa::kAvx;
      break;
    case dnnl::cpu_isa::sse41:
    case dnnl::cpu_isa::all:
    default:
      isa_ = CpuIsa::kSse;
  }
#ifdef _WIN32
  const char *lib_name = (isa_ == CpuIsa::kAvx) ? "libnnacl_avx.dll" : "libnnacl_sse.dll";
  handle_ = LoadLibrary(lib_name);
#else
#ifdef __arm__
  const char *lib_name = "libnnacl_aarch64.so";
#else
  const char *lib_name = (isa_ == CpuIsa::kAvx) ? "libnnacl_avx.so" : "libnnacl_sse.so";
#endif
  handle_ = dlopen(lib_name, RTLD_NOW | RTLD_LOCAL);
#endif
  if (!handle_) {
    LOG_ERROR("Load the shared lib %s error!", lib_name);
  }
}

CPUNnaclRegister::~CPUNnaclRegister() {
#ifdef _WIN32
  FreeLibrary(reinterpret_cast<HINSTANCE__ *>(handle_));
#else
  dlclose(handle_);
#endif
}

int CPUNnaclRegister::Register() {
  if (registed_) return 0;
#ifdef _WIN32
#define NNACL_FUNC_REG(func)                                                                           \
  func = reinterpret_cast<func##Ptr>(GetProcAddress(reinterpret_cast<HINSTANCE__ *>(handle_), #func)); \
  if (!func) {                                                                                         \
    LOG_ERROR("Get the address of symbol " #func " error!");                                           \
    return -1;                                                                                         \
  }
#else
#define NNACL_FUNC_REG(func)                                 \
  func = reinterpret_cast<func##Ptr>(dlsym(handle_, #func)); \
  if (!func) {                                               \
    LOG_ERROR("Get the address of symbol " #func " error!"); \
    return -1;                                               \
  }
#endif
  NNACL_FUNC_REG(DoSplit)
  NNACL_FUNC_REG(AdamFp32)
  NNACL_FUNC_REG(AdamDeltaFp32)
  NNACL_FUNC_REG(broadcast_to_int)
  NNACL_FUNC_REG(broadcast_to_float)
  NNACL_FUNC_REG(broadcast_to_bool)
  NNACL_FUNC_REG(ReluGrad)
  NNACL_FUNC_REG(Relu6Grad)
  NNACL_FUNC_REG(ElementAbsGrad)
  NNACL_FUNC_REG(SigmoidGrad)
  NNACL_FUNC_REG(TanhGrad)
  NNACL_FUNC_REG(Gather)
  NNACL_FUNC_REG(DoSlice)
  NNACL_FUNC_REG(DoSliceNoParallel)
  NNACL_FUNC_REG(DoStridedSliceGrad)
  NNACL_FUNC_REG(FastStride)
  NNACL_FUNC_REG(DoStridedSlice)
  NNACL_FUNC_REG(ElementOptAdd)
#undef NNACL_FUNC_REG
  registed_ = true;
  return 0;
}

}  // namespace kernel
}  // namespace mindspore
