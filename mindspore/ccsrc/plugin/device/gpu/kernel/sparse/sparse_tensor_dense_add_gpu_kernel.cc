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

#include "plugin/device/gpu/kernel/sparse/sparse_tensor_dense_add_gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kSparseTensorDenseAddInputsNum = 4;
constexpr int kSparseTensorDenseAddOutputsNum = 1;
}  // namespace
std::vector<std::pair<KernelAttr, SparseTensorDenseAddGpuKernelMod::SparseTensorDenseAddLaunchFunc>> SparseTensorDenseAddGpuKernelMod::func_list_ = {
  {
   KernelAttr()
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeFloat32)
     .AddOutputAttr(kNumberTypeFloat32),
  &SparseTensorDenseAddGpuKernelMod::LaunchKernel<float>
  },
  {
  KernelAttr()
    .AddInputAttr(kNumberTypeInt32)
    .AddInputAttr(kNumberTypeFloat16)
    .AddInputAttr(kNumberTypeInt32)
    .AddInputAttr(kNumberTypeFloat16)
    .AddOutputAttr(kNumberTypeFloat16),
  &SparseTensorDenseAddGpuKernelMod::LaunchKernel<half>}
  };

template <typename T>
bool SparseTensorDenseAddGpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseTensorDenseAddInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseTensorDenseAddOutputsNum, kernel_name_);
  size_t *x1_indices_addr = GetDeviceAddress<size_t>(inputs, 0);
  T *x1_values_addr = GetDeviceAddress<T>(inputs, 1);
  size_t *x1_shape_addr = GetDeviceAddress<size_t>(inputs, 2);
  T *x2_values_addr = GetDeviceAddress<T>(inputs, 3);
  T *y_addr = GetDeviceAddress<T>(outputs, 0);

  SparseTensorDenseAddKernel(static_cast<size_t>(input_elements_), x1_indices_addr, x1_values_addr, x1_shape_addr,
   x2_values_addr, y_addr, reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

bool SparseTensorDenseAddGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs) {
  // auto kernel_ptr = std::dynamic_pointer_cast<ops::SparseTensorDenseAdd>(base_operator);
  // MS_ERROR_IF_NULL_W_RET_VAL(kernel_ptr, false);

  // kernel_name_ = kernel_ptr->name();
  // if (inputs.size() != kSparseTensorDenseAddInputsNum || outputs.size() != kSparseTensorDenseAddOutputsNum) {
  //   MS_LOG(ERROR) << "For '" << kernel_name_ << "', input and output size must be " << kSparseTensorDenseAddInputsNum << " and "
  //                 << kSparseTensorDenseAddOutputsNum << ", but got " << inputs.size() << " and " << outputs.size();
  //   return false;
  // }

  // auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  // auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  // if (!pair.first) {
  //   MS_LOG(ERROR) << "'" << kernel_name_ << "' does not support this kernel data type: " << kernel_attr;
  //   return false;
  // }

  // kernel_func_ = func_list_[pair.second].second;
  // unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  return true;
}

int SparseTensorDenseAddGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs,
                               const std::map<uint32_t, tensor::TensorPtr> &) {
  int ret = KRET_OK;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs)) != 0) {
    MS_LOG(ERROR) << kernel_name_ << " reinit failed.";
    return ret;
  }
  std::vector<int64_t> input_shape_0 = inputs[0]->GetShapeVector();
  std::vector<int64_t> input_shape_1 = inputs[1]->GetShapeVector();
  std::vector<int64_t> input_shape_2 = inputs[2]->GetShapeVector();
  std::vector<int64_t> input_shape_3 = inputs[3]->GetShapeVector();
  std::vector<int64_t> output_shape = outputs[0]->GetShapeVector();
  auto in_shape_size_3 = input_shape_3.size();
  auto output_shape_size = output_shape.size();
  if (in_shape_size_3 != output_shape_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input four shape size should be the same as"
                  << " output shape size, but got input four shape size " << input_shape_3
                  << " output shape size" << output_shape_size;
    return KRET_RESIZE_FAILED;
  }
  // A Code Block For setting input and output shape.
  input_elements_ = output_shape.size();
  return KRET_OK;
}

std::vector<KernelAttr> SparseTensorDenseAddGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseTensorDenseAddLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseTensorDenseAdd, SparseTensorDenseAddGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
