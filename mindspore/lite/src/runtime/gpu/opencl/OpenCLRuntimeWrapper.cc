/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "src/runtime/gpu/opencl/OpenCLRuntimeWrapper.h"
#include <dlfcn.h>
#ifdef SHARING_MEM_WITH_OPENGL
#include <EGL/egl.h>
#endif
#include <vector>
#include <numeric>
#include <utility>
#include "include/errorcode.h"
#include "src/runtime/kernel/opencl/utils.h"
#include "src/runtime/gpu/opencl/opencl_allocator.h"
#include "src/common/file_utils.h"
#include "src/runtime/gpu/opencl/opencl_runtime.h"

using mindspore::kernel::CLErrorCode;

namespace mindspore::lite::opencl {

bool LoadSource(const std::string &program_name, const std::string &source) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->LoadSource(program_name, source);
}

int BuildKernel(const cl::Kernel &kernel, const std::string &program_name, const std::string &kernel_name,
                const std::vector<std::string> &build_options_ext) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->BuildKernel(kernel, program_name, kernel_name, build_options_ext);
}


cl_int SetKernelArg(const cl::Kernel &kernel,
                      uint32_t index,  void * const value,
                      const MemType mem_type) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->SetKernelArg(kernel, index, value, mem_type);
}

int RunKernel(const cl::Kernel &kernel, const cl::NDRange &global, const cl::NDRange &local,
              cl::CommandQueue *command_queue, cl::Event *event) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->RunKernel(kernel, global, local, command_queue, event);
}

bool SyncCommandQueue() {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->SyncCommandQueue();
}

int DeviceMaxWorkGroupSize() {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->DeviceMaxWorkGroupSize();
}
uint64_t GetMaxImage2DWidth() {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->GetMaxImage2DWidth();
}
uint64_t GetMaxImage2DHeight() {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->GetMaxImage2DHeight();
}
void *Malloc(size_t width, size_t height, size_t cl_dtype, void *data) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  ImageSize img_size{width, height, cl_dtype};
  return ocl_runtime->GetAllocator()->Malloc(img_size, data);
}

void *MapBuffer(void *host_ptr, int flags, bool sync) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->GetAllocator()->MapBuffer(host_ptr, flags, nullptr, sync);
}

int UnmapBuffer(void *host_ptr) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->GetAllocator()->UnmapBuffer(host_ptr, nullptr);
}

int ReadImage(void *buffer, void *dst_data) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->ReadImage(buffer, dst_data);
}

int WriteImage(void *buffer, void *src_data) {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->WriteImage(buffer, src_data);
}
std::shared_ptr<Allocator> GetAllocator() {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->GetAllocator();
}

bool GetFp16Enable() {
  lite::opencl::OpenCLRuntimeWrapper ocl_runtime_wrap;
  lite::opencl::OpenCLRuntime *ocl_runtime = ocl_runtime_wrap.GetInstance();
  return ocl_runtime->GetFp16Enable();
}

}  // namespace mindspore::lite::opencl
