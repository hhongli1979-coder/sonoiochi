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

#include "plugin/device/gpu/kernel/math/mode_gpu_kernel.h"

namespace mindspore {
namespace kernel {
bool ModeGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr_ = std::dynamic_pointer_cast<ops::Mode>(base_operator);
  kernel_name_ = kernel_ptr_->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the kernel type should be in [int32, int64], "
                  << "but got: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  unit_output_values_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kIndex0).first);
  unit_output_indices_size_ = abstract::TypeIdSize(kernel_attr.GetOutputAttr(kIndex1).first);
  dim_ = kernel_ptr_->get_dim();
  keepdim_ = kernel_ptr_->get_keepdim();
  return true;
}

int ModeGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                             const std::vector<KernelTensorPtr> &outputs,
                             const std::map<uint32_t, tensor::TensorPtr> &) {
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  for (const auto &output : outputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto output_shape = output->GetShapeVector();
    if (!IsValidShape(output_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  ResetResource();
  std::vector<int64_t> output_shape = std::vector<int64_t>(outputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                                           outputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  //std::cout<<"output_shape_size= "<<output_shape.size();
  //std::cout<<"output_shape_0= "<<output_shape[0];
  output_elements_ = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());
  if (output_elements_ == 0) {
    is_null_input_ = true;
  }
  input_shape_ = std::vector<size_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                     inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  input_elements_ = std::accumulate(input_shape_.begin(), input_shape_.end(), 1, std::multiplies<size_t>());
  input_dims_ = input_shape_.size();
  inner_size_ = input_shape_[dim_];
  outer_size_ = input_elements_ / input_shape_[dim_];

  input_size_list_.push_back(input_elements_ * unit_output_values_size_);
  output_size_list_.push_back(output_elements_ * unit_output_values_size_);
  output_size_list_.push_back(output_elements_ * unit_output_indices_size_);
  workspace_size_list_.push_back(input_dims_ * sizeof(size_t));
  workspace_size_list_.push_back(input_dims_ * sizeof(size_t));
  return KRET_OK;
}

template <typename T, typename S>
bool ModeGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                              const std::vector<AddressPtr> &workspace,
                                              const std::vector<AddressPtr> &outputs
                                              ) {
  T *input = GetDeviceAddress<T>(inputs, 0);
  T *output_values = GetDeviceAddress<T>(outputs, 0);
  S *output_indicies = GetDeviceAddress<S>(outputs, 1);
  size_t *d_transpose_input_shape = GetDeviceAddress<size_t>(workspace, 0);
  size_t *d_transpose_input_axis = GetDeviceAddress<size_t>(workspace, 1);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);

  for(size_t i=0;i<input_dims_;i++)
  {
  transpose_input_axis_[i]=i;
  transpose_input_shape_[i]=input_shape_[i];
  }
  //transpose_input_axis_[0]=1;
  //transpose_input_axis_[1]=2;
  //transpose_input_axis_[2]=0;
  //if(dim_==0){
  size_t index = transpose_input_axis_[dim_];
  for (size_t i = dim_; i < input_dims_ - 1; i++)
       {
		transpose_input_axis_[i] = transpose_input_axis_[i + 1];
		}
  transpose_input_axis_[input_dims_ - 1] = index;
  //}
  /*else{
  size_t temp = transpose_input_axis_[input_dims_-1];
  transpose_input_axis_[input_dims_-1]=transpose_input_axis_[dim_];
  transpose_input_axis_[dim_]=temp;
  }*/
  /*
  for(size_t i=0;i<input_dims_;i++)
  {
   printf("transpose_input_axis_=%zu",transpose_input_axis_[i]);
  }
  */

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
        cudaMemcpyAsync(d_transpose_input_shape, transpose_input_shape_, sizeof(size_t) * input_dims_,
                        cudaMemcpyHostToDevice, stream),
        "For Mode cuda memcpy transpose_input_shape failed!");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
        cudaMemcpyAsync(d_transpose_input_axis, transpose_input_axis_, sizeof(size_t) * input_dims_,
                        cudaMemcpyHostToDevice, stream),
        "For Mode cuda memcpy transpose_input_axis failed!");

  //printf("123");
  if(static_cast<int>(dim_)!=static_cast<int>(input_dims_-1))
  CalTranspose(input_elements_, input, d_transpose_input_shape, d_transpose_input_axis, input_dims_, input, stream);
  //printf("4567");
  CalMode(outer_size_, inner_size_, input, output_values, output_indicies, dim_, keepdim_, device_id_, stream);
  return true;
}

std::vector<std::pair<KernelAttr, ModeGpuKernelMod::ModeFunc>> ModeGpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<half,int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<float, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<double, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<uint8_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<int16_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<int32_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &ModeGpuKernelMod::LaunchKernel<int64_t, int64_t>}
   };

std::vector<KernelAttr> ModeGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, ModeFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Mode, ModeGpuKernelMod);
}  //  namespace kernel
}  //  namespace mindspore
