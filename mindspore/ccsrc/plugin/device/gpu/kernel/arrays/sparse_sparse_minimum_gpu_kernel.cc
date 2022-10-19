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

#include "plugin/device/gpu/kernel/arrays/sparse_sparse_minimum_gpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kSparseSparseMinimumInputsNum = 6;
constexpr int kSparseSparseMinimumOutputsNum = 2;
constexpr size_t kSparseSparseMinimumIndex0 = 0;
constexpr size_t kSparseSparseMinimumIndex1 = 1;
constexpr size_t kSparseSparseMinimumIndex2 = 2;
constexpr size_t kSparseSparseMinimumIndex3 = 3;
constexpr size_t kSparseSparseMinimumIndex4 = 4;
constexpr size_t kSparseSparseMinimumIndex5 = 5;
}

bool SparseSparseMinimumGpuKernelMod::Init(const BaseOperatorPtr &base_operator
                                                      , const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr_ = std::dynamic_pointer_cast<ops::SparseSparseMinimum>(base_operator);
  kernel_name_ = kernel_ptr_->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseSparseMinimumInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseSparseMinimumOutputsNum, kernel_name_);
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
        return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  is_need_retrieve_output_shape_ = true;
  indices_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kSparseSparseMinimumIndex0).first);
  values_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kSparseSparseMinimumIndex1).first);
  return true;
}

void SparseSparseMinimumGpuKernelMod::ResetResource() noexcept {
  real_output_size_ = 0;
  a_indices_shape_.clear();
  a_values_shape_.clear();
  dense_shape_.clear();
  b_indices_shape_.clear();
  b_values_shape_.clear();
  input_size_list_.clear();
  output_size_list_.clear();
  workspace_size_list_.clear();
}

void SparseSparseMinimumGpuKernelMod::CalWorkSpace() {
  auto a_values_num = a_values_shape_[0];
  auto b_values_num = b_values_shape_[0];
  size_t ab_status = (a_values_num * b_values_num) * sizeof(int64_t);
  size_t sum = sizeof(int64_t);
  size_t ab_status1 = (a_values_num + b_values_num) * sizeof(int64_t);
  size_t ab_status2 = (a_values_num + b_values_num) * sizeof(int64_t);
  workspace_size_list_.push_back(ab_status);
  workspace_size_list_.push_back(sum);
  workspace_size_list_.push_back(ab_status1);
  workspace_size_list_.push_back(ab_status2);
}


int SparseSparseMinimumGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                            const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::map<uint32_t, tensor::TensorPtr> &) {
  for (const auto &input : inputs) {
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  ResetResource();
  outputs_ = outputs;
  auto a_indices_shape = inputs.at(kSparseSparseMinimumIndex0)->GetShapeVector();
  auto a_values_shape = inputs.at(kSparseSparseMinimumIndex1)->GetShapeVector();
  auto dense_shape = inputs.at(kSparseSparseMinimumIndex2)->GetShapeVector();
  auto b_indices_shape = inputs.at(kSparseSparseMinimumIndex3)->GetShapeVector();
  auto b_values_shape = inputs.at(kSparseSparseMinimumIndex4)->GetShapeVector();
  rank_ = a_indices_shape.at(1);
  (void)std::transform(a_indices_shape.begin(), a_indices_shape.end(), std::back_inserter(a_indices_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(a_values_shape.begin(), a_values_shape.end(), std::back_inserter(a_values_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(dense_shape.begin(), dense_shape.end(), std::back_inserter(dense_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(b_indices_shape.begin(), b_indices_shape.end(), std::back_inserter(b_indices_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });
  (void)std::transform(b_values_shape.begin(), b_values_shape.end(), std::back_inserter(b_values_shape_),
                       [](int64_t x) { return x < 0 ? 0 : LongToSize(x); });

  a_indices_size_ = std::accumulate(a_indices_shape_.begin(), a_indices_shape_.end(), 1, std::multiplies<int64_t>());
  a_values_size_ = std::accumulate(a_values_shape_.begin(), a_values_shape_.end(), 1, std::multiplies<int64_t>());
  dense_shape_size_ = std::accumulate(dense_shape_.begin(), dense_shape_.end(), 1, std::multiplies<int64_t>());
  b_indices_size_ = std::accumulate(b_indices_shape_.begin(), b_indices_shape_.end(), 1, std::multiplies<int64_t>());
  b_values_size_ = std::accumulate(b_values_shape_.begin(), b_values_shape_.end(), 1, std::multiplies<int64_t>());
  if (a_indices_size_ == 0 || a_values_size_ == 0 || dense_shape_size_ == 0 || b_indices_size_ == 0 ||
      b_values_size_ == 0) {
    return KRET_UNKNOWN_SHAPE;
  }

  auto a_row_num = a_values_shape_[0];
  auto b_row_num = b_values_shape_[0];

  input_size_list_.push_back(a_indices_size_ * indices_size_);
  input_size_list_.push_back(a_values_size_ * values_size_);
  input_size_list_.push_back(b_indices_size_ * indices_size_);
  input_size_list_.push_back(b_values_size_ * values_size_);
  CalWorkSpace();
  output_size_list_.push_back((a_row_num + b_row_num) * rank_ * indices_size_);
  output_size_list_.push_back((a_row_num + b_row_num) * values_size_);
  return KRET_OK;
}


template <typename T, typename S>
bool SparseSparseMinimumGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (a_indices_size_ == 0 || a_values_size_ == 0 || dense_shape_size_ == 0 || b_indices_size_ == 0 ||
      b_values_size_ == 0) {
    return true;
  }
  auto a_indices_ptr = GetDeviceAddress<T>(inputs, kSparseSparseMinimumIndex0);
  MS_EXCEPTION_IF_NULL(a_indices_ptr);

  auto a_values_ptr = GetDeviceAddress<S>(inputs, kSparseSparseMinimumIndex1);
  MS_EXCEPTION_IF_NULL(a_values_ptr);
  auto dense_shape_ptr1 = GetDeviceAddress<T>(inputs, kSparseSparseMinimumIndex2);
  MS_EXCEPTION_IF_NULL(dense_shape_ptr1);
  auto b_indices_ptr = GetDeviceAddress<T>(inputs, kSparseSparseMinimumIndex3);
  MS_EXCEPTION_IF_NULL(b_indices_ptr);
  auto b_values_ptr = GetDeviceAddress<S>(inputs, kSparseSparseMinimumIndex4);
  MS_EXCEPTION_IF_NULL(b_values_ptr);
  auto dense_shape_ptr2 = GetDeviceAddress<T>(inputs, kSparseSparseMinimumIndex5);
  MS_EXCEPTION_IF_NULL(dense_shape_ptr2);
  auto sum_indices_ptr = GetDeviceAddress<T>(outputs, kSparseSparseMinimumIndex0);
  MS_EXCEPTION_IF_NULL(sum_indices_ptr);
  auto sum_values_ptr = GetDeviceAddress<S>(outputs, kSparseSparseMinimumIndex1);
  MS_EXCEPTION_IF_NULL(sum_values_ptr);
  auto ab_status_ptr = GetDeviceAddress<int64_t>(workspace, kSparseSparseMinimumIndex0);
  MS_EXCEPTION_IF_NULL(ab_status_ptr);
  auto sum_ptr = GetDeviceAddress<int64_t>(workspace, kSparseSparseMinimumIndex1);
  MS_EXCEPTION_IF_NULL(sum_ptr);
  auto ab_status_ptr1 = GetDeviceAddress<int64_t>(workspace, kSparseSparseMinimumIndex2);
  MS_EXCEPTION_IF_NULL(ab_status_ptr1);
  auto ab_status_ptr2 = GetDeviceAddress<int64_t>(workspace, kSparseSparseMinimumIndex3);
  MS_EXCEPTION_IF_NULL(ab_status_ptr2);
  int64_t a_indices_num = a_values_shape_[0];
  auto b_indices_num = b_values_shape_[0];
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(ab_status_ptr, static_cast<int64_t>(0),
     workspace.at(kSparseSparseMinimumIndex0)->size, cuda_stream_),
    "For SparseSparseMinimum, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(sum_ptr, static_cast<int64_t>(1),
     workspace.at(kSparseSparseMinimumIndex1)->size, cuda_stream_),
    "For SparseSparseMinimum, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
  cudaMemsetAsync(ab_status_ptr1, static_cast<int64_t>(kSparseSparseMinimumIndex3),
  workspace.at(kSparseSparseMinimumIndex2)->size, cuda_stream_),
    "For SparseSparseMinimum, failed to cudaMemset.");
    CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(ab_status_ptr2, static_cast<int64_t>(0),
    workspace.at(kSparseSparseMinimumIndex3)->size, cuda_stream_),
    "For SparseSparseMinimum, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_),
                                     "For SparseSparseMinimum, cudaStreamSynchronize failed.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(sum_indices_ptr, static_cast<T>(0),
    outputs.at(kSparseSparseMinimumIndex0)->size, cuda_stream_),
    "For SparseSparseMinimum, failed to cudaMemset.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
    cudaMemsetAsync(sum_values_ptr, static_cast<S>(0.0),
    outputs.at(kSparseSparseMinimumIndex1)->size, cuda_stream_),
    "For SparseSparseMinimum, failed to cudaMemset.");
  int64_t *x1_shape_addr = reinterpret_cast<int64_t *>(malloc(sizeof(int64_t)*rank_));
  int64_t *x2_shape_addr = reinterpret_cast<int64_t *>(malloc(sizeof(int64_t)*rank_));
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  cudaMemcpyAsync(x1_shape_addr, dense_shape_ptr1,
   rank_*sizeof(int64_t), cudaMemcpyDeviceToHost, cuda_stream_),
  "For SparseSparseMinimum, cudaMemcpyAsync failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
  cudaMemcpyAsync(x2_shape_addr, dense_shape_ptr2,
  rank_*sizeof(int64_t), cudaMemcpyDeviceToHost, cuda_stream_),
  "For SparseSparseMinimum, cudaMemcpyAsync failed.");
    for (int64_t n = 0; n < rank_; n++) {
    if (x1_shape_addr[n] != x2_shape_addr[n]) {
      MS_EXCEPTION(ValueError) << "For SparseSparseMinimum, operands' shapes do not match.";
    }
  }
  SparseSparseMinimum(a_indices_ptr, a_values_ptr, b_indices_ptr, b_values_ptr, sum_indices_ptr, sum_values_ptr,
             ab_status_ptr, sum_ptr, a_indices_num, b_indices_num,
             rank_, cuda_stream_, device_id_, ab_status_ptr1, ab_status_ptr2);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(&real_output_size_, sum_ptr, sizeof(int64_t), cudaMemcpyDeviceToHost, cuda_stream_),
    "For SparseSparseMinimum, cudaMemcpyAsync failed.");
  return true;
}

#define GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(ms_index_type, ms_value_type, index_type, value_type) \
  {                                                                                                                 \
    KernelAttr().AddInputAttr(ms_index_type).AddInputAttr(ms_value_type).                               \
    AddInputAttr(ms_index_type).AddInputAttr(ms_index_type).AddInputAttr(ms_value_type).                \
    AddInputAttr(ms_index_type).AddOutputAttr(ms_index_type).AddOutputAttr(ms_value_type),                \
      &SparseSparseMinimumGpuKernelMod::LaunchKernel<index_type, value_type>                                        \
  }

void SparseSparseMinimumGpuKernelMod::SyncData() {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(cuda_stream_),
                                     "For SparseSparseMinimum cudaStreamSynchronized failed.");
  std::vector<int64_t> sum_indices_shape = {real_output_size_, static_cast<int32_t>(rank_)};
  std::vector<int64_t> sum_values_shape = {real_output_size_};
  outputs_[kSparseSparseMinimumIndex0]->SetShapeVector(sum_indices_shape);
  outputs_[kSparseSparseMinimumIndex1]->SetShapeVector(sum_values_shape);
}

std::vector<std::pair<KernelAttr, SparseSparseMinimumGpuKernelMod::SparseSparseMinimumFunc>>
                                                    SparseSparseMinimumGpuKernelMod::func_list_ = {
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt8, int64_t, int8_t),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt16, int64_t, int16_t),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt32, int64_t, int32_t),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeInt64, int64_t, int64_t),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeUInt8, int64_t, uint8_t),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeUInt16, int64_t, uint16_t),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeFloat32, int64_t, float),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeFloat16, int64_t, half),
  GPU_SPARSE_SPARSE_MINIMUM_KERNEL_REGISTER(kNumberTypeInt64, kNumberTypeFloat64, int64_t, double),
};

std::vector<KernelAttr> SparseSparseMinimumGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseSparseMinimumFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseSparseMinimum, SparseSparseMinimumGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
