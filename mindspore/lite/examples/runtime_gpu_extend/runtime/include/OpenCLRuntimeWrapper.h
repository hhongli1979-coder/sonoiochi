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

#ifndef MINDSPORE_LITE_SRC_OPENCL_RUNTIME_WRAPPER_H_
#define MINDSPORE_LITE_SRC_OPENCL_RUNTIME_WRAPPER_H_
#include <vector>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <type_traits>
#include "CL/cl2.hpp"
#include "include/api/allocator.h"
//#include "dtype/type_id.h"
//#include "src/common/log_adapter.h"
//#include "src/runtime/gpu/opencl/opencl_wrapper.h"
//#include "src/runtime/gpu/opencl/opencl_allocator.h"
//#include "schema/gpu_cache_generated.h"

namespace mindspore::lite::opencl {
enum class MemType : char { BUF, IMG, SHARED };

bool LoadSource(const std::string &program_name, const std::string &source);

int BuildKernel(const cl::Kernel &kernel, const std::string &program_name, const std::string &kernel_name,
                const std::vector<std::string> &build_options_ext = {});

cl_int SetKernelArg(const cl::Kernel &kernel,
                    uint32_t index,  void * const value,
                    const MemType mem_type = MemType::IMG);

template <typename T>
typename std::enable_if<!std::is_pointer<T>::value, cl_int>::type SetKernelArg(
  const cl::Kernel &kernel, uint32_t index, const T value, const MemType mem_type = MemType::IMG) {
  return const_cast<cl::Kernel &>(kernel).setArg(index, value);
}

int RunKernel(const cl::Kernel &kernel, const cl::NDRange &global, const cl::NDRange &local,
              cl::CommandQueue *command_queue = nullptr, cl::Event *event = nullptr);

bool SyncCommandQueue();

int DeviceMaxWorkGroupSize();

uint64_t GetMaxImage2DWidth();
uint64_t GetMaxImage2DHeight();

void *Malloc(size_t width, size_t height, size_t cl_dtype, void *data = nullptr);

void *MapBuffer(void *host_ptr, int flags, bool sync = true);

int UnmapBuffer(void *host_ptr);

int ReadImage(void *buffer, void *dst_data);

int WriteImage(void *buffer, void *src_data);

std::shared_ptr<Allocator> GetAllocator();

bool GetFp16Enable();

}  // namespace mindspore::lite::opencl
#endif  // MINDSPORE_LITE_SRC_OPENCL_RUNTIME_WRAPPER_H_
