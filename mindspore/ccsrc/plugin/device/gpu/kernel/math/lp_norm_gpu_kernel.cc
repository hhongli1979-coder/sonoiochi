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

#include "plugin/device/gpu/kernel/math/lp_norm_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include <set>
#include "abstract/utils.h"
#include "kernel/common_utils.h"
#include "mindspore/core/ops/lp_norm.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/lp_norm_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
void GetTensorInfos(std::vector<size_t> input_shape, std::vector<size_t> axis,
                    std::vector<std::pair<size_t, size_t>> *batch_ptr,
                    std::vector<std::pair<size_t, size_t>> *reduce_ptr) {
  // Init.
  auto &batch = *batch_ptr;
  auto &reduce = *reduce_ptr;
  batch.clear();
  reduce.clear();

  if (input_shape.empty()) {
    return;
  }

  // Get stride of the shape of input.
  std::vector<size_t> input_stride(input_shape.size(), 1);
  for (size_t i = input_stride.size() - 1; i > 0; i--) {
    input_stride[i - 1] = input_stride[i] * input_shape[i];
  }

  // Get axis of batch part and reduce part.
  std::set<size_t> reduce_axis(axis.begin(), axis.end());
  std::set<size_t> batch_axis;
  for (size_t i = 0; i < input_shape.size(); i++) {
    if (reduce_axis.find(i) == reduce_axis.end()) {
      (void)batch_axis.insert(i);
    }
  }

  // Get stride & shape of batch part and reduce part.
  auto batch_iter = batch_axis.begin();
  auto reduce_iter = reduce_axis.begin();
  for (size_t i = 0; i < input_stride.size();) {
    size_t stride = 1, shape = 1;
    bool change = false;
    while (batch_iter != batch_axis.end() && i == *batch_iter) {
      stride = input_stride[i];
      shape *= input_shape[i];
      ++i;
      ++batch_iter;
      change = true;
    }
    if (change) {
      (void)batch.emplace_back(std::make_pair(stride, shape));
      continue;
    }
    while (reduce_iter != reduce_axis.end() && i == *reduce_iter) {
      stride = input_stride[i];
      shape *= input_shape[i];
      ++i;
      ++reduce_iter;
    }
    (void)reduce.emplace_back(std::make_pair(stride, shape));
  }
}
}  // namespace

bool LpNormGpuKernelMod::GetLpNormAttr(const BaseOperatorPtr &base_operator) {
  if (kernel_name_ != prim::kPrimLpNorm->name()) {
    MS_LOG(ERROR) << "For '" << prim::kPrimLpNorm->name() << "' , it's kernel name must be equal to LpNorm, but got "
                  << kernel_name_;
    return false;
  }
  auto kernel_ptr = std::make_shared<ops::LpNorm>(base_operator->GetPrim());

  axis_ = kernel_ptr->get_axis();
  int64_t p = kernel_ptr->get_p();
  is_p_zero_ = (p == 0);
  p_ = LongToFloat(p);
  epsilon_ = kernel_ptr->get_epsilon();
  return true;
}

void LpNormGpuKernelMod::InitWorkSpaceSizeList() {
  // The workspace for device input shape.
  const size_t device_input_shape_size = input_shape_.size() * sizeof(size_t);
  // The workspace for device output axis.
  const size_t device_axis_shape_size = output_axis_.size() * sizeof(size_t);
  // The workspace for device output stride.
  const size_t device_output_stride_size = output_stride_.size() * sizeof(size_t);

  workspace_size_list_.clear();
  workspace_size_list_ = {device_input_shape_size, device_axis_shape_size, device_output_stride_size};
  // If in half, ms need high precision, so malloc device middle output.
  if (data_type_ == kNumberTypeFloat16) {
    constexpr auto high_precision_unit = 2;
    const size_t device_middle_output = output_elements_ * sizeof(half) * high_precision_unit;
    workspace_size_list_.emplace_back(device_middle_output);
  }
}

bool LpNormGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                              const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return GetLpNormAttr(base_operator);
}

int LpNormGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs,
                               const std::map<uint32_t, tensor::TensorPtr> &) {
  if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto input_shape = LongVecToSizeVec(inputs.at(kIndex0)->GetShapeVector());
  auto output_shape = LongVecToSizeVec(outputs.at(kIndex0)->GetShapeVector());
  input_elements_ = std::accumulate(input_shape.begin(), input_shape.end(), size_t(1), std::multiplies<>());
  output_elements_ = std::accumulate(output_shape.begin(), output_shape.end(), size_t(1), std::multiplies<>());
  int64_t input_rank = SizeToLong(input_shape.size());
  std::vector<size_t> axis;
  (void)std::transform(axis_.begin(), axis_.end(), std::back_inserter(axis), [&input_rank](const int64_t &dim) {
    return dim < 0 ? LongToSize(dim + input_rank) : LongToSize(dim);
  });
  GetTensorInfos(input_shape, axis, &batch_, &reduce_);
  return KRET_OK;
}

template <typename T>
bool LpNormGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs) {
  auto input = GetDeviceAddress<T>(inputs, kIndex0);
  auto output = GetDeviceAddress<T>(outputs, kIndex0);
  LpNorm(input, input_elements_, output, output_elements_, p_, epsilon_, batch_, reduce_, device_id_,
         reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

std::vector<std::pair<KernelAttr, LpNormGpuKernelMod::LpNormFunc>> LpNormGpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &LpNormGpuKernelMod::LaunchKernel<half>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &LpNormGpuKernelMod::LaunchKernel<float>}};

std::vector<KernelAttr> LpNormGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, LpNormFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, LpNorm, LpNormGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
