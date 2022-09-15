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

#include "plugin/device/cpu/kernel/tensor_copy_cpu_kernel.h"

#include <algorithm>
#include <complex>
#include <functional>
#include <map>

#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t ktInput = 0;
constexpr size_t ktOutput = 0;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
}  // namespace

bool TensorCopyCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  auto input_shape = inputs[ktInput]->GetShapeVector();
  auto output_shape = outputs[ktOutput]->GetShapeVector();
  auto input_type = inputs[ktInput]->GetDtype();
  auto output_type = inputs[ktOutput]->GetDtype();

  auto copy_size = GetTypeByte(TypeIdToType(input_type));
  copy_size = std::accumulate(input_shape.begin(), input_shape.end(), copy_size, std::multiplies<size_t>());

  input_size_list_.push_back(copy_size);
  output_size_list_.push_back(copy_size);

  if ((input_type != output_type) || (input_shape != output_shape)) {
    MS_LOG(ERROR) << "The input and output check invalid, kernel: " << kernel_name_;
    return false;
  }
  return true;
}

int TensorCopyCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != 0) {
    return ret;
  }
  return 0;
}

#define TENSOR_MOVE_CPU_REG(MS_T, MS_S, T, S)  \
  KernelAttr().AddInputAttr(MS_T).AddOutputAttr(MS_T),     \
    &TensorCopyCpuKernelMod::LaunchKernel<T, S>

const std::vector<std::pair<KernelAttr, TensorCopyCpuKernelMod::KernelRunFunc>>
  &TensorCopyCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, TensorCopyCpuKernelMod::KernelRunFunc>> func_list = {
    {TENSOR_MOVE_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, int64_t, int64_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeInt32, kNumberTypeInt32, int32_t, int32_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeInt16, kNumberTypeInt16, uint16_t, int16_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeUInt32, kNumberTypeUInt32, uint32_t, uint32_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeUInt16, kNumberTypeUInt16, uint16_t, uint16_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeUInt8, kNumberTypeUInt8, uint8_t, uint8_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeUInt64, kNumberTypeUInt64, uint64_t, uint64_t)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeFloat32, kNumberTypeFloat32, float, float)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeFloat16, kNumberTypeFloat16, float, float)},
    {TENSOR_MOVE_CPU_REG(kNumberTypeBool, kNumberTypeBool, bool, bool)},
    };
  return func_list;
}


template <typename T, typename S>
bool TensorCopyCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                          const std::vector<kernel::AddressPtr> & /* workspace */,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  auto input = GetDeviceAddress<T>(inputs, 0);
  auto output = GetDeviceAddress<S>(outputs, 0);

  auto ret = memcpy_s(output, outputs[0]->size, input, inputs[0]->size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Output memcpy error: " << ret;
  }
  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, TensorMove, TensorCopyCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
