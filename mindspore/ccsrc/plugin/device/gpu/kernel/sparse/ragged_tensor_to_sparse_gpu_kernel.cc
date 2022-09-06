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

#include "plugin/device/gpu/kernel/sparse/ragged_tensor_to_sparse_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include <memory>
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/ragged_tensor_to_sparse_impl.cuh"
#include "include/common/utils/anfalgo.h"
#include <iostream>
namespace mindspore {
namespace kernel {

bool RaggedTensorToSparseGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  std::cout << "init start"  << std::endl;
  constexpr size_t outputs_num = 3;
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), outputs_num, kernel_name_);

  kernel_name_ = base_operator->GetPrim()->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());

  if (!is_match) {
    MS_LOG(ERROR) << kernel_name_ << " does not support this kernel data type: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  splits_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(0).first);
  values_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(inputs.size()-1).first);
  return true; 
}

void RaggedTensorToSparseGpuKernelMod::ResetResource() noexcept {
  rt_nested_splits_shape_.clear();
  rt_dense_values_shape_.clear();
  len_each_row.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

int RaggedTensorToSparseGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  std::cout << "resize start"  << std::endl;
  ResetResource();

  rank_ = inputs.size() - 1;
  for (size_t i = 0; i < rank_; i++){
    auto row_len =  inputs.at(i)->GetShapeVector();
    if(row_len[0] == 0){
       MS_LOG(EXCEPTION) << "ragged splits can not be empty";
    }
    len_each_row.push_back(row_len[0]);
    input_size_list_.push_back(row_len[0] * splits_size_);
  }
  auto rt_dense_values_shape = inputs.at(rank_)->GetShapeVector();
  
//cal rt_dense_values_size_
  (void)std::transform(rt_dense_values_shape.begin(), rt_dense_values_shape.end(), std::back_inserter(rt_dense_values_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  rt_dense_values_size_ = std::accumulate(rt_dense_values_shape_.begin(), rt_dense_values_shape_.end(), 1, std::multiplies{});

  //input_space
  input_size_list_.push_back(rt_dense_values_size_ * values_size_);
  //work_space
  //indices part
  auto dimension = rank_ + 1;
  indices_index_size = dimension * sizeof(size_t);
  indices_temp_size = dimension * sizeof(size_t);
  row_count_size = dimension * splits_size_;
  //shape_part
  static_count_size = sizeof(size_t);
  shape_temp_size = dimension * splits_size_;
  len_each_row_size = rank_ * sizeof(size_t);
  //value_part
  value_dim_ = rt_dense_values_shape_.size();
  value_shape_size =  value_dim_ * sizeof(size_t);
  //check error
  error_flag_size = sizeof(size_t);

  workspace_size_list_.push_back(indices_index_size);
  workspace_size_list_.push_back(indices_temp_size);
  workspace_size_list_.push_back(row_count_size);
  workspace_size_list_.push_back(static_count_size);
  workspace_size_list_.push_back(shape_temp_size);
  workspace_size_list_.push_back(len_each_row_size);
  workspace_size_list_.push_back(value_shape_size);
  workspace_size_list_.push_back(rank_ * 8);
  workspace_size_list_.push_back(error_flag_size);
  //output_space
  auto rt_dense_values_num = rt_dense_values_size_;
  output_size_list_.push_back((rank_ + value_dim_) * rt_dense_values_num * sizeof(int64_t));
  output_size_list_.push_back(rt_dense_values_num * values_size_);
  output_size_list_.push_back((rank_ + value_dim_) * sizeof(int64_t));

  return KRET_OK;
}

template <typename T, typename S>
bool RaggedTensorToSparseGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {                                      
  
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  //read rt_nested_splits
  std::unique_ptr<T *[]> inputs_host_;
  inputs_host_ = std::make_unique<T *[]>(rank_);
  for (size_t i = 0; i < rank_; i++) {
    inputs_host_[i] = GetDeviceAddress<T>(inputs, i);
  }
  T **rt_nested_splits_ptr = GetDeviceAddress<T *>(workspace, 7);
  cudaMemcpyAsync(rt_nested_splits_ptr,inputs_host_.get(), sizeof(T *) * rank_, cudaMemcpyHostToDevice, cuda_stream_);
//get addr 
  //--input/output
  auto rt_dense_values_ptr = GetDeviceAddress<S>(inputs, inputs.size()-1);
  auto sparse_indices_ptr = GetDeviceAddress<int64_t>(outputs, 0);
  auto sparse_values_ptr = GetDeviceAddress<S>(outputs, 1);
  auto sparse_dense_shape_ptr = GetDeviceAddress<int64_t>(outputs, 2);
  //--workspace
  auto indices_index_ptr = GetDeviceAddress<size_t>(workspace, 0);
  auto indices_temp_ptr = GetDeviceAddress<size_t>(workspace, 1);
  auto row_count_ptr = GetDeviceAddress<T>(workspace, 2);
  auto static_count_ptr = GetDeviceAddress<size_t>(workspace, 3);
  auto shape_temp_ptr = GetDeviceAddress<T>(workspace, 4);
  auto len_each_row_ptr = GetDeviceAddress<size_t>(workspace, 5);
  auto value_shape_ptr = GetDeviceAddress<size_t>(workspace, 6);
  auto error_flag_ptr = GetDeviceAddress<size_t>(workspace, 7);

  size_t value_num = rt_dense_values_size_;
  
  cudaMemcpyAsync(len_each_row_ptr, len_each_row.data(), sizeof(size_t) * rank_, cudaMemcpyHostToDevice, cuda_stream_);
  cudaMemcpyAsync(value_shape_ptr, rt_dense_values_shape_.data(), value_shape_size, cudaMemcpyHostToDevice, cuda_stream_);
  size_t error_flag = 0;
  RaggedTensorToSparse(rt_nested_splits_ptr, rt_dense_values_ptr, 
                       sparse_indices_ptr, sparse_values_ptr, sparse_dense_shape_ptr, 
                       rank_, indices_index_ptr, indices_temp_ptr, row_count_ptr,
                       static_count_ptr, shape_temp_ptr, len_each_row_ptr, 
                       value_num, value_dim_, value_shape_ptr, error_flag_ptr, &error_flag,
                       device_id_, cuda_stream_); 
  if(error_flag == 1) {
    MS_EXCEPTION(ValueError) << "First value of ragged splits must be 0.";
  }
  else if(error_flag == 2) {
    MS_EXCEPTION(ValueError) << "Ragged splits should be non decreasing.";
  }
  else if(error_flag == 3) {
    MS_EXCEPTION(ValueError) << "Final value of each ragged split must match the length of the following ragged splits.";
  }
  else if(error_flag == 4) {
    MS_EXCEPTION(ValueError) << "Final value of ragged splits must match the length of the corresponding ragged values.";
  }
  
  return true;
}

#define GPU_KERNEL_REGISTER(ms_rt_nested_splits_type, ms_rt_dense_values_type, T, S)  \
  {                                                                                   \
    KernelAttr()                                                                      \
      .AddInputAttr(ms_rt_nested_splits_type)                                         \
      .AddInputAttr(ms_rt_nested_splits_type)                                         \
      .AddInputAttr(ms_rt_nested_splits_type)                                         \
      .AddInputAttr(ms_rt_dense_values_type)                                          \
      .AddOutputAttr(kNumberTypeInt64)                                                \
      .AddOutputAttr(ms_rt_dense_values_type)                                         \
      .AddOutputAttr(kNumberTypeInt64),                                               \
      &RaggedTensorToSparseGpuKernelMod::LaunchKernel<T, S>                           \
  }


std::vector<std::pair<KernelAttr, RaggedTensorToSparseGpuKernelMod::RaggedTensorToSparseLaunchFunc>> RaggedTensorToSparseGpuKernelMod::func_list_ = {
  
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeBool, int32_t, bool),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeUInt8, int32_t, uint8_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeInt8, int32_t, int8_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeUInt16, int32_t, uint16_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeInt16, int32_t, int16_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeInt32, int32_t, int32_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeInt64, int32_t, int64_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeFloat16, int32_t, half),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeFloat32, int32_t, float),
  GPU_KERNEL_REGISTER(kNumberTypeInt32, kNumberTypeFloat64, int32_t, double),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeBool, int64_t, bool),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeUInt8, int64_t, uint8_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt8, int64_t, int8_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeUInt16, int64_t, uint16_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt16, int64_t, int16_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt32, int64_t, int32_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt64, int64_t, int64_t),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeFloat16, int64_t, half),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeFloat32, int64_t, float),
  GPU_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeFloat64, int64_t, double),

};

std::vector<KernelAttr> RaggedTensorToSparseGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, RaggedTensorToSparseGpuKernelMod::RaggedTensorToSparseLaunchFunc> &pair) {
      return pair.first;
    });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, RaggedTensorToSparse, RaggedTensorToSparseGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore