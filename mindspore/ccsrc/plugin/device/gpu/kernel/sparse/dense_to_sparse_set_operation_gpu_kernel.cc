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

#include "plugin/device/gpu/kernel/sparse/dense_to_sparse_set_operation_gpu_kernel.h"
#include <functional>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <utility>
#include <string>
#include <vector>
#include <algorithm>
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/dense_to_sparse_set_operation_impl.cuh"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kInputsNum = 4;
constexpr int kOutputsNum = 3;
constexpr size_t kAIndex = 0;
constexpr size_t kBIndicesIndex = 1;
constexpr size_t kBValuesIndex = 2;
constexpr size_t kBShapeIndex = 3;
constexpr size_t kOutputIndicesIndex = 0;
constexpr size_t kOutputValuesIndex = 1;
constexpr size_t kOutputShapeIndex = 2;
constexpr size_t kIntermediateResIndex = 0;
constexpr size_t kGroupIndicesIndex = 1;
constexpr size_t kAShapeIndex = 2;
constexpr size_t kGroupShapeIndex = 3;
constexpr size_t kSet2SetSizesIndex = 4;
constexpr size_t kAWork = 5;
constexpr size_t kBValuesWork = 6;
constexpr size_t kRunningGroupIndicesIndex = 7;
constexpr size_t kA_B = 0;
constexpr size_t kB_A = 1;
constexpr size_t kUnion = 2;
constexpr size_t kIntersection = 3;
}  // namespace

bool GroupShape(const std::vector<size_t> &input_shape, std::vector<size_t> &grouped_shape) {
  if (input_shape.size() < 2) {
    return false;
  }
  grouped_shape.assign(input_shape.begin(), input_shape.end() - 1);
  return true;
}

bool DenseToSparseSetOperationGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {                         
  auto kernel_ptr = std::dynamic_pointer_cast<ops::DenseToSparseSetOperation>(base_operator);                                  
  kernel_name_ = base_operator->GetPrim()->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputsNum, kernel_name_);
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  is_need_retrieve_output_shape_ = true;
  set_operation_ = kernel_ptr->get_set_operation();  
  kernel_func_ = func_list_[index].second;
  indices_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kBIndicesIndex).first);
  values_size_  = abstract::TypeIdSize(kernel_attr.GetInputAttr(kBValuesIndex).first);
  return true;
}

void DenseToSparseSetOperationGpuKernelMod::ResetResource() noexcept {
  a_shape_.clear();
  b_indices_shape_.clear();
  b_values_shape_.clear();
  b_shape_shape_.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

int DenseToSparseSetOperationGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
                                  const std::map<uint32_t, tensor::TensorPtr> &) {                                 
  ResetResource();
  outputs_ = outputs;
  auto a_shape = inputs.at(kAIndex)->GetShapeVector();
  auto b_indices_shape = inputs.at(kBIndicesIndex)->GetShapeVector();
  auto b_values_shape = inputs.at(kBValuesIndex)->GetShapeVector();
  auto b_shape_shape = inputs.at(kBShapeIndex)->GetShapeVector();
  (void)std::transform(a_shape.begin(), a_shape.end(), std::back_inserter(a_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(b_indices_shape.begin(), b_indices_shape.end(), std::back_inserter(b_indices_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(b_values_shape.begin(), b_values_shape.end(), std::back_inserter(b_values_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });                
  (void)std::transform(b_shape_shape.begin(), b_shape_shape.end(), std::back_inserter(b_shape_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });                                         
  a_size_ = std::accumulate(a_shape_.begin(), a_shape_.end(), 1, std::multiplies{});
  b_indices_size_ = std::accumulate(b_indices_shape_.begin(), b_indices_shape_.end(), 1, std::multiplies{});
  b_values_size_ = std::accumulate(b_values_shape_.begin(), b_values_shape_.end(), 1, std::multiplies{});
  b_shape_size_ = std::accumulate(b_shape_shape_.begin(), b_shape_shape_.end(), 1, std::multiplies{});
  if (a_size_ == 0 ||  b_indices_size_ == 0 || b_values_size_ == 0 || b_shape_size_ ==0) {
    return KRET_UNKNOWN_SHAPE;
  }
  input_size_list_.push_back(a_size_ * values_size_);
  input_size_list_.push_back(b_indices_size_ * indices_size_);
  input_size_list_.push_back(b_values_size_ * values_size_);
  input_size_list_.push_back(b_shape_size_ * sizeof(int64_t));
  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);
  kernel_name_ = prim->name();
  if((prim->GetAttr("b_last_dim"))){
    b_last_dim_ = GetValue<int64_t>(prim->GetAttr("b_last_dim"));}
  dims_number_ = a_shape.size();  
  int64_t a_last_dim_ = a_shape_[dims_number_ - 1];  
  int64_t group_shape_num_sum = a_size_/a_last_dim_;
  size_t intermediate_res = (a_last_dim_ + b_last_dim_) * values_size_;
  workspace_size_list_.push_back(intermediate_res);
  workspace_size_list_.push_back((dims_number_ - 1) * sizeof(int64_t));
  workspace_size_list_.push_back(dims_number_ * sizeof(size_t));
  workspace_size_list_.push_back((dims_number_-1) * sizeof(size_t));
  workspace_size_list_.push_back(group_shape_num_sum * sizeof(size_t));  
  workspace_size_list_.push_back(a_size_ * values_size_);
  workspace_size_list_.push_back(b_values_size_ * values_size_);
  workspace_size_list_.push_back((dims_number_ - 1)* group_shape_num_sum * sizeof(int64_t));
  output_size_list_.push_back((a_size_ + b_values_size_) * a_shape_.size() * sizeof(int64_t));
  output_size_list_.push_back((a_size_ + b_values_size_) * values_size_);
  output_size_list_.push_back(a_shape_.size() * sizeof(int64_t));
  return KRET_OK;
}

template <typename T>
bool DenseToSparseSetOperationGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {                             
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto a_ptr = GetDeviceAddress<T>(inputs, kAIndex);
  auto b_indices_ptr = GetDeviceAddress<int64_t>(inputs, kBIndicesIndex);
  auto b_values_ptr = GetDeviceAddress<T>(inputs, kBValuesIndex);
  auto intermediate_res_ptr = GetDeviceAddress<T>(workspace, kIntermediateResIndex);
  int64_t *group_indices_d = GetDeviceAddress<int64_t>(workspace, kGroupIndicesIndex);
  size_t *a_shape_d = GetDeviceAddress<size_t>(workspace, kAShapeIndex);
  size_t *group_shape_d = GetDeviceAddress<size_t>(workspace, kGroupShapeIndex);  
  size_t *set2_set_sizes_d = GetDeviceAddress<size_t>(workspace, kSet2SetSizesIndex);
  T *a_work_d = GetDeviceAddress<T>(workspace, kAWork);
  T *b_values_work_d = GetDeviceAddress<T>(workspace, kBValuesWork);
  int64_t *running_group_indices_d = GetDeviceAddress<int64_t>(workspace, kRunningGroupIndicesIndex);
  auto output_indices_ptr = GetDeviceAddress<int64_t>(outputs, kOutputIndicesIndex);
  auto output_values_ptr = GetDeviceAddress<T>(outputs, kOutputValuesIndex);
  auto output_shape_ptr = GetDeviceAddress<int64_t>(outputs, kOutputShapeIndex);
  size_t set_operation = 0;
  if ("a-b" == set_operation_) {
    set_operation = kA_B;
  } else if ("b-a" == set_operation_) {
    set_operation = kB_A;
  } else if ("intersection" == set_operation_) {
    set_operation = kUnion;
  } else if ("union" == set_operation_) {
    set_operation = kIntersection;
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "," << set_operation_ << " is an invalid set_operation.";
  }
  int64_t a_last_dim = a_shape_[dims_number_ - 1];  
  std::vector<size_t> group_shape; 
  GroupShape(a_shape_,group_shape);
  auto set2_nums = b_values_shape_[0];
  int64_t num_elements = std::accumulate(group_shape.begin(), group_shape.end(), 1L, std::multiplies<int64_t>());
  size_t group_shape_array[group_shape.size()]={0}; 
  for(size_t i= 0; i < group_shape.size() ; i++)
  {group_shape_array[i] = group_shape[i];}
  size_t set2_set_sizes_h[num_elements]={0};  
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_),
    "For DenseToSparseSetOperation, cudaStreamSynchronize failed.");  
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(set2_set_sizes_d, 0, workspace.at(kSet2SetSizesIndex)->size, cuda_stream_),
    "For DenseToSparseSetOperation, failed to cudaMemset.");        
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(a_shape_d, a_shape_.data(), a_shape_.size()*sizeof(size_t), cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(cuda_stream_)),
    "For DenseToSparseSetOperation, cudaMemcpyAsync failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(group_shape_d, group_shape.data(), group_shape.size()*sizeof(size_t), cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(cuda_stream_)),
    "For DenseToSparseSetOperation, cudaMemcpyAsync failed."); 
  // std::cout<<"start CalSparseStride"<<std::endl;    
  CalSparseStride(num_elements, b_indices_ptr, group_shape_d, running_group_indices_d, set2_nums, dims_number_, 
                  set2_set_sizes_d, device_id_, cuda_stream_);
  // std::cout<<"end CalSparseStride"<<std::endl;
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(set2_set_sizes_h, set2_set_sizes_d, num_elements*sizeof(size_t), cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(cuda_stream_)),
    "For DenseToSparseSetOperation, cudaMemcpyAsync failed."); 
  //   for(int i = 0;i<num_elements;i++){
  //     std::cout<<"set2_set_sizes_h["<<i<<"] is"<<set2_set_sizes_h[i]<<std::endl;
  // }  
  output_length_ = DenseToSparseSetOperation(a_ptr, b_values_ptr, a_work_d, b_values_work_d, a_size_,b_values_size_, set_operation, 
                                            set2_set_sizes_h, num_elements, a_last_dim, dims_number_, intermediate_res_ptr, 
                                            group_indices_d, a_shape_d,
                                            output_indices_ptr, output_values_ptr, output_shape_ptr,
                                            device_id_, cuda_stream_);
  return true;
}

void DenseToSparseSetOperationGpuKernelMod::SyncData() {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_),
                                     "For DenseToSparseSetOperation cudaStreamSynchronized failed.");
  std::vector<int64_t> output_indices_shape = {output_length_, int64_t(dims_number_)};
  std::vector<int64_t> output_values_shape = {output_length_};
  std::vector<int64_t> output_shape_shape = {int64_t(dims_number_)};
  outputs_[kOutputIndicesIndex]->SetShapeVector(output_indices_shape);
  outputs_[kOutputValuesIndex]->SetShapeVector(output_values_shape);
  outputs_[kOutputShapeIndex]->SetShapeVector(output_shape_shape);
}

#define GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(ms_value_type,value_type)                                 \
  {                                                                                                                 \
    KernelAttr()                                                                                                    \
      .AddInputAttr(ms_value_type)                                                                                  \
      .AddInputAttr(kNumberTypeInt64)                                                                               \
      .AddInputAttr(ms_value_type)                                                                                  \
      .AddInputAttr(kNumberTypeInt64)                                                                               \
      .AddOutputAttr(kNumberTypeInt64)                                                                              \
      .AddOutputAttr(ms_value_type)                                                                                 \
      .AddOutputAttr(kNumberTypeInt64),                                                                             \
      &DenseToSparseSetOperationGpuKernelMod::LaunchKernel<value_type>                                              \
  }

std::vector<std::pair<KernelAttr, DenseToSparseSetOperationGpuKernelMod::DenseToSparseSetOperationLaunchFunc>> DenseToSparseSetOperationGpuKernelMod::func_list_ = {
  GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt8,int8_t),
  GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt16,int16_t),
  GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt32,int32_t),
  GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeInt64,int64_t),
  GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeUInt8,uint8_t),
  GPU_DENSE_TO_SPARSE_SET_OPERATION_KERNEL_REGISTER(kNumberTypeUInt16,uint16_t),
};

std::vector<KernelAttr> DenseToSparseSetOperationGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, DenseToSparseSetOperationGpuKernelMod::DenseToSparseSetOperationLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, DenseToSparseSetOperation, DenseToSparseSetOperationGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
