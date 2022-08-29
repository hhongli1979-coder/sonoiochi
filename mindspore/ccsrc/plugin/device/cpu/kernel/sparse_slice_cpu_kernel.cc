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

#include "plugin/device/cpu/kernel/sparse_slice_cpu_kernel.h"
#include <algorithm>
#include <complex>
#include <map>
#include <utility>
#include <string>
#include <cmath>
#include "kernel/common_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/eigen/eigen_common_utils.h"


namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kIndicesShapeSize = 2;
constexpr size_t kInputsNum = 5;
constexpr size_t kOutputsNum = 3;
constexpr char kKernelName[] = "SparseSlice";


#define CHECKSPARSEINDICES(dtype1, dtype2, indices, shapes, num, x_name)     \
  if (dtype1 == kNumberTypeInt32) {                                          \
    CheckSparseIndicesLegal<int32_t, int32_t>(indices, shapes, num, x_name); \
  } else {                                                                   \
    CheckSparseIndicesLegal<int64_t, int64_t>(indices, shapes, num, x_name); \
  }
}  // namespace

template <typename T, typename S>
void SparseSliceCpuKernelMod::CheckSparseIndicesLegal(void *indices_addr, void *shape_addr, size_t num,
                                                   std::string x_name) {
  auto indices_val = reinterpret_cast<T *>(indices_addr);
  auto shape_val = reinterpret_cast<S *>(shape_addr);
  int64_t shape_num = 2;
  for (int i = 0; i < shape_num; i++) {
    if (shape_val[i] <= 0) {
      MS_EXCEPTION(ValueError) << "For SparseSlice, the " << x_name << "_shape should be positive,"
                               << " while get shape [" << shape_val[0] << ", " << shape_val[1] << "]";
    }
  }
  for (size_t i = 0; i < num; i++) {
    int64_t row = static_cast<int64_t>(shape_val[0]);
    int64_t col = static_cast<int64_t>(shape_val[1]);
    int64_t indices_row = static_cast<int64_t>(indices_val[i]);
    int64_t indices_col = static_cast<int64_t>(indices_val[i + num]);
    if ((indices_row >= row) || indices_col >= col || indices_row < 0 || indices_col < 0) {
      MS_EXCEPTION(ValueError) << "For SparseSlice, the " << x_name << "_indices"
                               << " row value:" << indices_row << ", col value: " << indices_col << " out of bounds."
                               << " Row should between [0," << row << "]. Col should between [0," << col << "].";
    }
  }
  for (size_t i = 0; i < 2 * num; i++){
    if (indices_val[i] < 0){
      MS_EXCEPTION(ValueError) << "For SparseSlice, the " << x_name << "_indices should be positive"
                               << " while get indices" << indices_val[i];
    }
  }
}

void SparseSliceCpuKernelMod::CheckParam(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputsNum, kKernelName);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputsNum, kKernelName);
}

void SparseSliceCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  CheckParam(kernel_node);

  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  auto indices_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  if (indices_shape.size() != kIndicesShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', it requires 'indices' must be a " << kIndicesShapeSize
                      << "-D Tensor, but got " << indices_shape.size() << "-D";
  }
  auto values_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  if (AnfAlgo::IsShapesDynamic({values_shape, indices_shape})) {
    return;
  }
  if (values_shape.size() != 1 || values_shape[0] != indices_shape[0]) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'values' must be a 1-D Tensor and the first dimension length "
                         "must be equal to the first dimension length of 'indices', but got 'values' shape: "
                      << Vector2Str(values_shape) << " and 'indices' shape: " << Vector2Str(indices_shape);
  }
  input_indices_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex0);
  if (input_indices_dtype_ != kNumberTypeInt64) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dtype of 'indices' must be int64 but got "
                  << TypeIdToType(input_indices_dtype_)->ToString();
  }
  output_values_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex1);
  input_shape_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex2);
  input_start_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex3);
  input_size_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kIndex4);
  input_indices_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kIndex0);
  input_values_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kIndex1);
  input_size_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, kIndex4);
  output_indices_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, kIndex0);
  output_values_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, kIndex1);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, kIndex2);
  input_indices_num_ = input_indices_shape_[1]; 
  input_values_num_ = input_indices_shape_[0];
}

bool SparseSliceCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                  const std::vector<AddressPtr> &outputs) {
  switch (output_values_dtype_) {
    case kNumberTypeUInt8: {
      LaunchKernel<uint8_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt8: {
      LaunchKernel<int8_t>(inputs, outputs);
      break;
    }
    case kNumberTypeUInt16: {
      LaunchKernel<uint16_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt16: {
      LaunchKernel<int16_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt32: {
      LaunchKernel<int32_t>(inputs, outputs);
      break;
    }
    case kNumberTypeInt64: {
      LaunchKernel<int64_t>(inputs, outputs);
      break;
    }
    case kNumberTypeFloat16: {
      LaunchKernel<float16>(inputs, outputs);
      break;
    }
    case kNumberTypeFloat32: {
      LaunchKernel<float>(inputs, outputs);
      break;
    }
    case kNumberTypeFloat64: {
      LaunchKernel<double>(inputs, outputs);
      break;
    }
    case kNumberTypeComplex64: {
      LaunchKernel<std::complex<float>>(inputs, outputs);
      break;
    }
    case kNumberTypeComplex128: {
      LaunchKernel<std::complex<double>>(inputs, outputs);
      break;
    }
    case kNumberTypeBool: {
      LaunchKernel<bool>(inputs, outputs);
      break;
    }
    default: {
      MS_EXCEPTION(TypeError) << "For SparseSlice, the output dtype error.";
    }
  }
  return true;
}

template <typename T>
void SparseSliceCpuKernelMod::Slice(int64_t *input_indices, T *input_values, int64_t *input_shape, int64_t *start, int64_t *size, 
                                    int64_t *output_indices, T *output_values, int64_t *output_dense_shape) {                          
  int64_t dims = input_indices_num_;  
  std::vector<int64_t> dimsVec(dims, 0); 
  for (int dim = 0; dim < dims; dim++) {
    const auto input_size = input_shape[dim];  
    const int64_t start_index = start[dim];     
    const int64_t slice_size = size[dim];    

    if (start_index + slice_size < input_size) {       
      dimsVec[dim] = slice_size;              
    } else if (start_index < input_size) {
      dimsVec[dim] = input_size - start_index;
    } else {
      dimsVec[dim] = 0;
    }
  }
  auto output_shape_shape = dimsVec;   

  const auto input_indices_t =
      (EigenTensor(input_indices_shape_, input_indices)).matrix<int64_t>();
  const auto input_values_t =
      (EigenTensor(input_values_shape_, input_values)).vec<T>();
  int count = 0;
  int dim_size = input_values_num_;      
  for (int i = 0; i < dim_size; i++) {
    bool hit = true;
    for (int dim = 0; dim < dims; dim++) {
      if (!(start[dim] <= input_indices_t(i, dim) &&
            input_indices_t(i, dim) < start[dim] + size[dim])) {                                                                                   
        hit = false;
        break;
      }
    }
    if (!hit) {
      continue;
    }
    count++;
  }
 
  auto output_indices_t =
      (EigenTensor(output_indices_shape_, output_indices)).matrix<int64_t>();
  auto output_values_t =
      (EigenTensor(output_values_shape_, output_values)).vec<T>();
  auto output_shape_t  =
      EigenTensor(output_shape_shape, output_dense_shape).tensor<int64_t, 1>();
  for (int dim = 0; dim < output_shape_[0]; ++dim) {
    const auto input_size = output_shape_shape[dim];
    output_shape_t(dim) = input_size;
  }
  int index = 0;
  for (int i = 0; i < dim_size && index < count; i++) {
    bool hit = true;
    for (int dim = 0; dim < dims; dim++) {
      if (!(start[dim] <= input_indices_t(i, dim) &&
            input_indices_t(i, dim) < start[dim] + size[dim])) {
        hit = false;
        break;
      }
    }
    if (!hit) {
      continue;
    }
    output_values_t(index) = static_cast<T>(input_values_t(i));
    for (int64_t dim = 0; dim < dims; dim++) {
      output_indices_t(index, dim) = input_indices_t(i, dim) - start[dim];
    }
    index++;
  }
}

template <typename T>
void SparseSliceCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);
  auto input_indices_addr = reinterpret_cast<int64_t *>(inputs[0]->addr);
  auto input_values_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto input_shape_addr = reinterpret_cast<int64_t *>(inputs[2]->addr);
  auto input_start_addr = reinterpret_cast<int64_t *>(inputs[3]->addr);
  auto input_size_addr = reinterpret_cast<int64_t *>(inputs[4]->addr);
  auto output_indices_addr = reinterpret_cast<int64_t *>(outputs[0]->addr);
  auto output_values_addr = reinterpret_cast<T *>(outputs[1]->addr);
  auto output_shape_addr = reinterpret_cast<int64_t *>(outputs[2]->addr);
  CHECKSPARSEINDICES(input_indices_dtype_, input_shape_dtype_, input_indices_addr, input_shape_addr, input_values_num_, "input");

  Slice<T>(input_indices_addr, input_values_addr, input_shape_addr, input_start_addr, input_size_addr,
                 output_indices_addr, output_values_addr, output_shape_addr);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseSlice, SparseSliceCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore