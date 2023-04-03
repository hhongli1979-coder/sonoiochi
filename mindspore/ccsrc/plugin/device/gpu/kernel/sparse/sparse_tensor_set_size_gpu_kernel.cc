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
#include "plugin/device/gpu/kernel/sparse/sparse_tensor_set_size_gpu_kernel.h"
#include <thrust/host_vector.h>
#include <thrust/scan.h>
#include <thrust/unique.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/adjacent_difference.h>
#include <thrust/device_vector.h>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kIndex2 = 2;
constexpr size_t kSetSizeInputsNum = 3;
constexpr size_t kSetSizeOutputsNum = 1;
}  // namespace

bool SetSizeGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->GetPrim()->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSetSizeInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSetSizeOutputsNum, kernel_name_);
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << kernel_name_ << " does not support this kernel data type: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  auto kernel_ptr = std::dynamic_pointer_cast<ops::SetSize>(base_operator);
  validate_indices_ = kernel_ptr->get_validate_indices();
  size_of_value_ = GetTypeByte(TypeIdToType(inputs.at(kIndex1)->GetDtype()));
  return true;
}

int SetSizeGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs,
                                const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != KRET_OK) {
    return ret;
  }
  auto values_shape = inputs[kIndex1]->GetShapeVector();
  shape_ = inputs[kIndex2]->GetShapeVector();
  vals_num_ = static_cast<size_t>(values_shape[0]);
  output_shape_ = outputs[kIndex0]->GetShapeVector();
  dims_ = shape_[0];
  workspace_size_list_.clear();
  workspace_size_list_.emplace_back(output_shape_[0] * sizeof(int32_t));
  workspace_size_list_.emplace_back(dims_ * sizeof(int64_t));
  return KRET_OK;
}

template <typename T>
bool SetSizeGpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &workspace,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  if (outputs[0]->size == 0) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', output memory size should be greater than 0, but got 0.";
    return true;
  }
  stream_ptr_ = reinterpret_cast<cudaStream_t>(cuda_stream_);
  if (stream_ptr_ == nullptr) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', stream_ptr_ should not be nullptr";
    return false;
  }
  output_t_ = static_cast<int32_t *>(outputs[kIndex0]->addr);
  indices_t_ = static_cast<int64_t *>(inputs[kIndex0]->addr);
  shape_t_ = static_cast<int64_t *>(inputs[kIndex2]->addr);
  T *vals_t = static_cast<T *>(inputs[kIndex1]->addr);
  strides_.resize(dims_ - kIndex1);
  if (dims_ > kIndex1) {
    strides_[dims_ - kIndex2] = kIndex1;
  }
  dst_shape_.resize(dims_);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(dst_shape_.data(), shape_t_, dims_ * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_ptr_),
    "cudaMemcpyAsync output failed");
  for (size_t d = 0; d < dims_ - 1; ++d) {
    output_size_ = output_size_ * dst_shape_[d];
  }
  for (int d = dims_ - 3; d >= 0; --d) {
    strides_[d] = strides_[d + 1] * dst_shape_[d + 1];
  }
  int32_t *count = GetDeviceAddress<int32_t>(workspace, kIndex0);
  int64_t *kernel_strides = GetDeviceAddress<int64_t>(workspace, kIndex1);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(kernel_strides, strides_.data(), dims_ * sizeof(int64_t), cudaMemcpyHostToDevice, stream_ptr_),
    "cudaMemcpyAsync output failed");
  if (outputs[0]->size == 0) {
    MS_LOG(WARNING) << "For '" << kernel_name_ << "', output memory size should be greater than 0, but got 0.";
    return false;
  }
  std::vector<int64_t> indices_t(vals_num_ * dims_ + 1);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(indices_t.data(), indices_t_, vals_num_ * dims_ * sizeof(int64_t),
                                                     cudaMemcpyDeviceToHost, stream_ptr_),
                                     "cudaMemcpyAsync output failed");
  for (unsigned int i = 0; i < vals_num_ && validate_indices_; ++i) {
    if (!IndicesValid(i, indices_t)) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', dataType not allowed.";
      return false;
    }
  }
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(count, 0, output_size_ * sizeof(int32_t), stream_ptr_),
                                     "cudaMemsetAsync failed");
  CalSetSizeInts(indices_t_, vals_num_, dims_, kernel_strides, device_id_, stream_ptr_, output_size_, count);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(count, 0, output_size_ * sizeof(int32_t), stream_ptr_),
                                     "cudaMemsetAsync failed");
  thrust::host_vector<int32_t> presum_count_host(output_size_ + 1);
  thrust::host_vector<int32_t> count_host(output_size_);
  thrust::host_vector<int32_t> tem_out(output_size_);
  thrust::host_vector<T> tem_val(vals_num_);
  cudaMemcpyAsync(count_host.data(), count,  output_size_ * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_ptr_);
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(tem_val.data(), vals_t, vals_num_ * sizeof(T),
                                                     cudaMemcpyDeviceToHost, stream_ptr_),
                                     "cudaMemcpyAsync output failed");
  cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr_));
  thrust::exclusive_scan(count_host.begin(),
                         count_host.begin() + output_size_ + 1,
                         presum_count_host.begin());
  for (size_t idx = 0; idx <= output_size_; idx++) {
    std::unordered_set<T> mid_val;
    for (int32_t start_idx = presum_count_host[idx]; start_idx < presum_count_host[idx + 1]; start_idx++) {
      mid_val.insert(tem_val[start_idx]);
    }
    tem_out[idx] = SizeToLong(mid_val.size());
  }
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(output_t_, 0, output_size_ * sizeof(T), stream_ptr_),
                                     "cudaMemsetAsync failed");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(output_t_, tem_out.data(), output_size_ * sizeof(T), cudaMemcpyDeviceToHost, stream_ptr_),
    "cudaMemcpyAsync output failed");
  return true;
}

bool SetSizeGpuKernelMod::IndicesValid(int64_t n, const std::vector<int64_t> &indices_t) {
  bool valid = true;
  bool different = false;
  bool increasing = true;
  for (size_t di = 0; di < dims_; ++di) {
    if (indices_t[(n * dims_) + di] < 0 || indices_t[(n * dims_) + di] >= dst_shape_[di]) {
      valid = false;
      break;
    }
    if (n != 0) {
      int64_t diff = indices_t[(n * dims_) + di] - indices_t[((n - 1) * dims_) + di];
      if (diff > 0) {
        different = true;
      }
      if (!different && diff < 0) {
        increasing = false;
        break;
      }
    }
  }
  if (n == 0) {
    different = true;
  }
  if (!valid) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices is out of bounds, index=" << n << ".";
    return false;
  }
  if (!increasing) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices is out of order, index=" << n << ".";
    return false;
  }
  if (!different) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices is repeated, index=" << n << ".";
    return false;
  }
  return true;
}

std::vector<std::pair<KernelAttr, SetSizeGpuKernelMod::SetSizeLaunchFunc>> SetSizeGpuKernelMod::func_list_ = {
  {{KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32),
    &SetSizeGpuKernelMod::LaunchKernel<int8_t>},
   {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt16)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32),
    &SetSizeGpuKernelMod::LaunchKernel<int16_t>},
   {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt32)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32),
    &SetSizeGpuKernelMod::LaunchKernel<int32_t>},
   {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32),
    &SetSizeGpuKernelMod::LaunchKernel<int64_t>},
   {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeUInt8)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32),
    &SetSizeGpuKernelMod::LaunchKernel<uint8_t>},
   {KernelAttr()
      .AddInputAttr(kNumberTypeInt64)
      .AddInputAttr(kNumberTypeUInt16)
      .AddInputAttr(kNumberTypeInt64)
      .AddOutputAttr(kNumberTypeInt32),
    &SetSizeGpuKernelMod::LaunchKernel<uint16_t>}}};  // namespace kernel

std::vector<KernelAttr> SetSizeGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SetSizeLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SetSize, SetSizeGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
