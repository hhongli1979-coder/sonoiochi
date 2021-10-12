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

#include "backend/kernel_compiler/gpu/rl/tensor_array_create_kernel.h"
#include "backend/kernel_compiler/common_utils.h"
#include "runtime/device/gpu/gpu_tensor_array.h"
#include "runtime/device/gpu/gpu_tensor_array_manager.h"

namespace mindspore {
namespace kernel {
using namespace mindspore::device::gpu;
TensorArrayCreateKernel::TensorArrayCreateKernel() {}

const std::vector<size_t> &TensorArrayCreateKernel::GetInputSizeList() const { return input_size_list_; }

const std::vector<size_t> &TensorArrayCreateKernel::GetOutputSizeList() const { return output_size_list_; }

const std::vector<size_t> &TensorArrayCreateKernel::GetWorkspaceSizeList() const { return workspace_size_list_; }

bool TensorArrayCreateKernel::Init(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  auto shape = GetAttr<std::vector<int64_t>>(kernel_node, "element_shape");
  for (auto i : shape) {
    shapes_.push_back(LongToSize(i));
  }
  type_ = GetAttr<TypePtr>(kernel_node, "dtype");
  InitSizeLists();
  return true;
}

void TensorArrayCreateKernel::InitSizeLists() { output_size_list_.push_back(sizeof(int64_t)); }

bool TensorArrayCreateKernel::Launch(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                     const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  // Create a tensorarray, and generate an unique handle.
  int64_t tensor_array_handle = TensorArrayMgr::GetInstance().tensor_array_handle_count;
  auto name = "TensorArray_" + std::to_string(tensor_array_handle);
  TensorArrayPtr tensor_array = std::make_shared<TensorArray>(name, type_, shapes_);
  MS_EXCEPTION_IF_NULL(tensor_array);
  auto out_addr = GetDeviceAddress<int64_t>(outputs, 0);
  // Set handle to out_addr.
  CHECK_CUDA_RET_WITH_EXCEPT(kernel_node_,
                             cudaMemcpyAsync(out_addr, &tensor_array_handle, sizeof(int64_t), cudaMemcpyHostToDevice,
                                             reinterpret_cast<cudaStream_t>(stream_ptr)),
                             "Create TensorArray failed");
  MS_LOG(INFO) << "Create handle id " << tensor_array_handle;
  // put tensorarray to a saved map : map<handle, tensorarray> in tensorarray manager.
  TensorArrayMgr::GetInstance().AddTensorArrayToMap(tensor_array_handle, tensor_array);
  // Increase the handle count for creating other tensorarray.
  TensorArrayMgr::GetInstance().tensor_array_handle_count++;
  return true;
}
}  // namespace kernel
}  // namespace mindspore
