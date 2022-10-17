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

#include "plugin/device/gpu/kernel/other/dynamic_stitch_gpu_kernel.h"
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
using KernelRunFunc = DynamicStitchGpuKernelMod::KernelRunFunc;
}  // namespace
bool DynamicStitchGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->GetPrim()->name();
  // Inputs: (indexlist, datalist)
  size_t input_num = inputs.size();
  n_ = input_num / kDivNum2;
  auto index_type = inputs[0]->GetDtype();
  auto data_type = inputs[n_]->GetDtype();
  data_type_size_ = GetDtypeNbyte(TypeIdToString(data_type, true));
  auto index_size = GetDtypeNbyte(TypeIdToString(index_type, true));
  auto first_data_shape = inputs[n_]->GetShapeVector();
  auto first_index_dims = inputs[0]->GetShapeVector().size();
  one_data_ele_num_ = 1;
  for (size_t d = first_index_dims; d < first_data_shape.size(); ++d) {
    one_data_ele_num_ *= first_data_shape[d];
  }
  workspace_size_list_.push_back(index_size);
  is_need_retrieve_output_shape_ = true;  // A dynamic shape operator.
  return true;
}

int DynamicStitchGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs,
                                      const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  MS_LOG_ERROR << "inputs shape ";
  for (auto i : inputs) {
    MS_LOG_ERROR << i->GetShapeVector();
  }
  MS_LOG_ERROR << "outputs shape ";
  for (auto i : outputs) {
    MS_LOG_ERROR << i->GetShapeVector();
  }

  if (KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost) == static_cast<int>(KRET_RESIZE_FAILED)) {
    MS_LOG(WARNING) << kernel_name_ << " reinit failed.";
    return static_cast<int>(KRET_RESIZE_FAILED);
  }
  // get input_shape
  outputs_ = outputs;
  return static_cast<int>(KRET_OK);
}

bool DynamicStitchGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                             const std::vector<AddressPtr> &workspace,
                                             const std::vector<AddressPtr> &outputs) {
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

const std::vector<std::pair<KernelAttr, KernelRunFunc>> &DynamicStitchGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, KernelRunFunc>> func_list = {
    {KernelAttr().AddSkipCheckAttr(true), &DynamicStitchGpuKernelMod::LaunchKernel}};

  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, DynamicStitch, DynamicStitchGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
