/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/other/dynamic_stitch_gpu_kernel_v2.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/dynamic_stitch_impl.cuh"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kDivNum2 = 2;
}
bool DynamicStitchGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->GetPrim()->name();
  // Inputs: (indexlist, datalist)
  size_t input_num = inputs.size();
  n_ = input_num / kDivNum2;
  auto index_type = inputs[0]->GetDtype();
  auto data_type = inputs[n_]->GetDtype();
  data_size_ = GetDtypeNbyte(TypeIdToString(data_type, true));
  index_size_ = GetDtypeNbyte(TypeIdToString(index_type, true));
  is_need_retrieve_output_shape_ = true;  // A dynamic shape operator.
  return true;
}

void DynamicStitchGpuKernelMod::ResetResource() noexcept {
  input_shape_.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

int DynamicStitchGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs,
                                      const std::map<uint32_t, tensor::TensorPtr> &) {
  ResetResource();
  outputs_ = outputs;
  for (size_t i = 0; i < n_; i++) {
    auto data_shape = inputs[n_ + i]->GetShapeVector();
    size_t data_size = std::accumulate(data_shape.begin(), data_shape.end(), size_t(1), std::multiplies<size_t>());
    auto index_shape = inputs[i]->GetShapeVector();
    size_t index_size = std::accumulate(index_shape.begin(), index_shape.end(), size_t(1), std::multiplies<size_t>());
    //  Data size
    input_size_list_.push_back(data_size * data_size_);
    // Index size
    input_size_list_.insert(input_size_list_.begin() + i, index_size * index_size_);
  }
  if (std ::any_of(input_size_list_.begin(), input_size_list_.end(), [](size_t i) { return i < 0; })) {
    return KRET_UNKNOWN_SHAPE;
  }
  workspace_size_list_.push_back(index_size_);
  size_t output_size = 0;
  for (size_t i = n_; i < input_size_list_.size(); i++) {
    output_size += input_size_list_[i];
  }
  output_size_list_.push_back(output_size);
  return KRET_OK;
}

bool DynamicStitchGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                       const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto max_index_dev = GetDeviceAddress<int>(workspace, 0);
  auto output_addr = GetDeviceAddress<unsigned char>(outputs, 0);
  // Init output  and max_index with 0
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(output_addr, 0, output_size_list_[0], cuda_stream_),
                                     "Init output with cudamemset failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(max_index_dev, 0, sizeof(int), cuda_stream_),
                                     "Init max_index_dev with cudamemset failed");

  for (size_t i = 0; i < n_; i++) {
    auto index_addr = GetDeviceAddress<int>(inputs, i);
    auto data_addr = GetDeviceAddress<unsigned char>(inputs, n_ + i);
    size_t index_num = input_size_list_[i] / sizeof(int);
    CallStitch(index_addr, data_addr, output_addr, index_num, one_data_ele_num_ * data_type_size_, max_index_dev,
               cuda_stream_);
  }
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(&max_index_, max_index_dev, sizeof(int), cudaMemcpyDeviceToHost, cuda_stream_),
    "Copy max_index failed")
  return true;
}

void DynamicStitchGpuKernelMod::SyncData() {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_), "cudaStreamSynchronized failed");
  auto output_shape = outputs_[0]->GetShapeVector();
  output_shape[0] = max_index_ + 1;
  outputs_[kIndex0]->SetShapeVector(std::vector<int64_t>(output_shape.begin(), output_shape.end()));
}

std::vector<KernelAttr> DynamicStitchGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list = {KernelAttr().AddSkipCheckAttr(true)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, DynamicStitch, DynamicStitchGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
