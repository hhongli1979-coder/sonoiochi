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

#include "plugin/device/gpu/kernel/arrays/tensor_copy_gpu_kernel.h"
#include <algorithm>
#include <functional>
#include "kernel/common_utils.h"
#include "mindspore/core/abstract/utils.h"

namespace mindspore {
namespace kernel {

bool TensorCopyGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                      const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs) {
  MS_ERROR_IF_NULL_W_RET_VAL(base_operator, false);
  kernel_name_ = base_operator->name();

  auto input_shapes = inputs.at(kIndex0)->GetShapeVector();
  auto output_shapes = outputs.at(kIndex0)->GetShapeVector();
  auto input_type = inputs.at(kIndex0)->GetDtype();
  auto output_type = outputs.at(kIndex0)->GetDtype();

  if ((input_type != output_type) || (input_shapes != output_shapes)) {
    MS_LOG(ERROR) << "The input and output check invalid, kernel: " << kernel_name_;
  }

  copy_size_ = GetTypeByte(TypeIdToType(input_type));
  copy_size_ = std::accumulate(input_shapes.begin(), input_shapes.end(), copy_size_, std::multiplies<size_t>());
  InitSizeLists();
  return true;
}

int TensorCopyGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                              const std::vector<KernelTensorPtr> &inputs,
                                              const std::vector<KernelTensorPtr> &outputs,
                                              const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost)) != KRET_OK) {
    return ret;
  }
  return KRET_OK;
}

void TensorCopyGpuKernelMod::InitSizeLists() {
  input_size_list_.push_back(copy_size_);
  output_size_list_.push_back(copy_size_);
}

template <typename T, typename S>
bool TensorCopyGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto input = GetDeviceAddress<T>(inputs, 0);
  auto output = GetDeviceAddress<S>(outputs, 0);

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(output, input, copy_size_, cudaMemcpyDeviceToDevice,
                                     reinterpret_cast<cudaStream_t>(stream_ptr)),
                                     "Copy value failed.");
  return true;
}

}  // namespace kernel
}  // namespace mindspore
