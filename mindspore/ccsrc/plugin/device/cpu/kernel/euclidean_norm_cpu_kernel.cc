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

#include "plugin/device/cpu/kernel/euclidean_norm_cpu_kernel.h"
#include <cmath>
#include <string>
#include <algorithm>
#include <utility>
#include <complex>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
namespace mindspore{
namespace kernel {
namespace {
constexpr size_t kEuclideanNormInputsNum = 2;
constexpr size_t kEuclideanNormOutputsNum = 1;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
}  // namespace

void EuclideanNormCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  shape_ = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  axes_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "EuclideanNorm does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

template <typename t>
void EuclideanNormCpuKernelMod::EuclideanNormTypical(t* input_data, int axes, double* output_data, ShapeVector dims, int32_t rank) {
  uint32_t inner = 1;
  uint32_t outer = 1;
  uint32_t depth = 1;
  for (int32_t i = 0; i < rank; ++i) {
    if (i < axes) {
      inner *= dims[i];
    }
    else if (i > axes) {
      outer *= dims[i];
    }
    else {
      depth = dims[i];
    }
  } // end for
  std::cout<<"inner:"<<inner<<std::endl;
  std::cout<<"outer:"<<outer<<std::endl;
  std::cout<<"depth:"<<depth<<std::endl;
  for (size_t inner_index = 0; inner_index < inner; ++inner_index) {
      for (size_t outer_index = 0; outer_index < outer; ++outer_index) {
        auto temp =static_cast<t>(0);
        for (size_t depth_index = 0; depth_index < depth; ++depth_index) {
          size_t index = outer_index;
          index += outer * depth * inner_index;
          index += depth_index * outer;
          if constexpr ((std::is_same_v<t, complex64>) || (std::is_same_v<t, complex128>)) {
            temp = temp.real();
            double real = input_data[index].real();
            double img = input_data[index].imag();
            temp += real*real+img*img;
          } else {
            temp += input_data[index] * input_data[index];
          }
          std::cout<<index<<",temp:"<<temp<<std::endl;
        } // end for
        if constexpr ((std::is_same_v<t, complex64>) || (std::is_same_v<t, complex128>)) {
          output_data[inner_index * outer + outer_index] =static_cast<double>(sqrt(temp.real()));
        } else {
          output_data[inner_index * outer + outer_index] =static_cast<double>(sqrt(temp));
        }
      } 
    }   
}

void EuclideanNormCpuKernelMod::EuclideanNormProcess(double* input_data, int axes, double* output_data, ShapeVector dims, int32_t rank) {
  uint32_t inner = 1;
  uint32_t outer = 1;
  uint32_t depth = 1;
  for (int32_t i = 0; i < rank; ++i) {
    if (i < axes) {
      inner *= dims[i];
    }
    else if (i > axes) {
      outer *= dims[i];
    }
    else {
      depth = dims[i];
    }
  } // end for
  std::cout<<"inner:"<<inner<<std::endl;
  std::cout<<"outer:"<<outer<<std::endl;
  std::cout<<"depth:"<<depth<<std::endl;
  for (size_t inner_index = 0; inner_index < inner; ++inner_index) {
      for (size_t outer_index = 0; outer_index < outer; ++outer_index) {
        double temp = 0;
        for (size_t depth_index = 0; depth_index < depth; ++depth_index) {
          size_t index = outer_index;
          index += outer * depth * inner_index;
          index += depth_index * outer;
          temp += input_data[index] * input_data[index];
          std::cout<<index<<",temp:"<<temp<<std::endl;
        } // end for
        output_data[inner_index * outer + outer_index] = sqrt(temp);
      } 
    }   
}

template <typename T>
bool EuclideanNormCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &, 
                                             const std::vector<AddressPtr> &outputs){
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEuclideanNormInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEuclideanNormOutputsNum, kernel_name_);
  auto *input_data = reinterpret_cast<T *>(inputs[0]->addr);
  auto axis_ = reinterpret_cast<int64_t *>(inputs[1]->addr);
  auto *output_data = reinterpret_cast<T *>(outputs[0]->addr);
  int input_dim_length = SizeToInt(shape_.size());//shape_就是dims吧
  std::vector<int64_t> axes;
  int num_axes = axes_shape[0];
  int data_num = 1;
  for(int i=0; i < input_dim_length; ++i) {
    data_num*=shape_[i];
  }
  for(int i = 0; i < num_axes; ++i) {
    if(axis_[i]<0){axis_[i] += input_dim_length;}
    axes.push_back(axis_[i]);
  }
  sort(axes.begin(),axes.end(),std::greater<int>());
  double input[data_num];
  double output[data_num];
  EuclideanNormTypical<T>(input_data, axes.back(), input, shape_, input_dim_length);
  data_num = data_num/shape_[axes.back()];
  shape_[axes.back()] = 1;
  axes.pop_back();
  int flag = 1;
  while(axes.begin()!=axes.end()) {
    if(flag%2==1) {
      EuclideanNormProcess(input, axes.back(), output, shape_, input_dim_length);
      data_num = data_num/shape_[axes.back()];
      shape_[axes.back()] = 1;
      axes.pop_back();
      flag = 2;
    } else {
      EuclideanNormProcess(output, axes.back(), input, shape_, input_dim_length);
      data_num = data_num/shape_[axes.back()];
      shape_[axes.back()] = 1;
      axes.pop_back();
      flag = 1;
      }
    }
  std::cout<<"Process compute success"<<std::endl;
  if(flag == 1) {
    for(int j=0;j<data_num;++j) {
      output_data[j] = static_cast<T>(input[j]);
    }
    std::cout<<"get output success"<<std::endl;
  } else {
    for(int j=0;j<data_num;++j) {
      output_data[j] = static_cast<T>(output[j]);
    }
    std::cout<<"get output success"<<std::endl;
  }
  return true;
}

std::vector<std::pair<KernelAttr, EuclideanNormCpuKernelMod::EuclideanNormFunc>> EuclideanNormCpuKernelMod::func_list_=
{{KernelAttr()
    .AddInputAttr(kNumberTypeUInt8)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeUInt8),
  &EuclideanNormCpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeUInt16)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeUInt16),
  &EuclideanNormCpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeUInt32)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeUInt32),
  &EuclideanNormCpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeUInt64)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeUInt64),
  &EuclideanNormCpuKernelMod::LaunchKernel<uint64_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeInt8)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeInt8),
  &EuclideanNormCpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeInt16)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeInt16),
  &EuclideanNormCpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeInt32)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeInt32),
  &EuclideanNormCpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeInt64)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeInt64),
  &EuclideanNormCpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeFloat16)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeFloat16),
  &EuclideanNormCpuKernelMod::LaunchKernel<float16>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeFloat32)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeFloat32),
  &EuclideanNormCpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeFloat64)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeFloat64),
  &EuclideanNormCpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeComplex64)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeComplex64),
  &EuclideanNormCpuKernelMod::LaunchKernel<complex64>},
  {KernelAttr()
    .AddInputAttr(kNumberTypeComplex128)
    .AddInputAttr(kNumberTypeInt32)
    .AddOutputAttr(kNumberTypeComplex128),
  &EuclideanNormCpuKernelMod::LaunchKernel<complex128>}
};

std::vector<KernelAttr> EuclideanNormCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                      [](const std::pair<KernelAttr, EuclideanNormFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EuclideanNorm, EuclideanNormCpuKernelMod);
}  //namespace kernel
}  //namespace minspore
