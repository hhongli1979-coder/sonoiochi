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

#include "plugin/device/cpu/kernel/eigen/edit_distance_cpu_kernel.h"
#include <memory.h>
#include <ctime>
#include <string>
#include <functional>
#include <algorithm>
#include <map>
#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"
#include "sparse/sparse_tensor.h"
#include "ops/edit_distance.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr char normalize[] = "normalize";
constexpr size_t kMaximumInputsNum = 6;
constexpr size_t kMaximumOutputsNum = 1;
}  // namespace
bool EditDistanceCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::EditDistance>(base_operator);
  if (!kernel_ptr) {
    MS_LOG(ERROR) << "Cast EditDistance ops failed!";
    return false;
  }
  kernel_name_ = kernel_ptr->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMaximumInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMaximumOutputsNum, kernel_name_);

  if (!kernel_ptr->HasAttr(normalize)) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "' has no kernel attribute: " << normalize << ".";
    return false;
  }
  normalize_ = GetValue<bool>(kernel_ptr->GetAttr(normalize));

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, EditDistanceLaunchFunc> &pair) { return pair.first; });
  auto [is_match, index] = MatchKernelAttr(kernel_attr, support_list);
  if (!is_match) {
    MS_LOG(ERROR) << "EditDistance does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

bool EditDistanceCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                      const std::vector<KernelTensorPtr> &outputs,
                                      const std::map<uint32_t, tensor::TensorPtr> &others) {
  if (!NativeCpuKernelMod::Resize(base_operator, inputs, outputs, others)) {
    MS_LOG(WARNING) << kernel_name_ << " reinit failed.";
    return false;
  }
  for (size_t i = 0; i < kMaximumInputsNum; ++i) {
    shapes_.push_back(inputs[i]->GetShapeVector());
  }
  shapes_.push_back(outputs[0]->GetShapeVector());
  return true;
}

template <typename T>
static void UpdateResult(GroupIterable &hypothesis_grouper, GroupIterable &truth_grouper,
                         GroupIterable::IteratorStep &hypothesis_iter, GroupIterable::IteratorStep &truth_iter,
                         Eigen::TensorMap<Eigen::Tensor<float, 1, Eigen::RowMajor>> &output_t,
                         std::vector<int64_t> &output_strides, bool &normalize_) {
  while (hypothesis_iter != hypothesis_grouper.end()) {  // zero-length truths
    Group hypothesis_j = *hypothesis_iter;
    std::vector<int64_t> g_hypothesis = hypothesis_j.group();
    auto hypothesis_seq = hypothesis_j.values<T>();
    auto loc = std::inner_product(g_hypothesis.begin(), g_hypothesis.end(), output_strides.begin(), int64_t{0});
    output_t(loc) = hypothesis_seq.size();
    if (normalize_ && output_t(loc) != 0.0f) {
      output_t(loc) = std::numeric_limits<float>::infinity();
    }
    ++hypothesis_iter;
  }
  while (truth_iter != truth_grouper.end()) {  // missing hypotheses
    Group truth_i = *truth_iter;
    std::vector<int64_t> g_truth = truth_i.group();
    auto truth_seq = truth_i.values<T>();
    auto loc = std::inner_product(g_truth.begin(), g_truth.end(), output_strides.begin(), int64_t{0});
    output_t(loc) = (normalize_) ? 1.0 : truth_seq.size();
    ++truth_iter;
  }
}

template <typename T1, typename T2>
bool EditDistanceCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &workspace,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  MS_LOG(INFO) << "EditDistance kernel launch begin.";
  const Tensor_t hypothesis_indices(inputs[kIndex0], shapes_[kIndex0]);
  const Tensor_t hypothesis_values(inputs[kIndex1], shapes_[kIndex1]);
  const Tensor_t hypothesis_shape(inputs[kIndex2], shapes_[kIndex2]);
  const Tensor_t truth_indices(inputs[kIndex3], shapes_[kIndex3]);
  const Tensor_t truth_values(inputs[kIndex4], shapes_[kIndex4]);
  const Tensor_t truth_shape(inputs[kIndex5], shapes_[kIndex5]);
  std::vector<int64_t> hypothesis_st_shape(
    reinterpret_cast<int64_t *>(inputs[kIndex2]->addr),
    reinterpret_cast<int64_t *>(inputs[kIndex2]->addr) + shapes_[kIndex2][kIndex0]);
  std::vector<int64_t> truth_st_shape(reinterpret_cast<int64_t *>(inputs[kIndex5]->addr),
                                      reinterpret_cast<int64_t *>(inputs[kIndex5]->addr) + shapes_[kIndex5][kIndex0]);
  // Assume indices are sorted in row-major order.
  std::vector<int64_t> sorted_order(truth_st_shape.size());
  std::iota(sorted_order.begin(), sorted_order.end(), 0);

  SparseTensor hypothesis;
  SparseTensor::Create(hypothesis_indices, hypothesis_values, hypothesis_st_shape, sorted_order, &hypothesis);
  SparseTensor truth;
  SparseTensor::Create(truth_indices, truth_values, truth_st_shape, sorted_order, &truth);

  // Group dims 0, 1, ..., RANK - 1.  The very last dim is assumed
  // to store the variable length sequences.
  std::vector<int64_t> group_dims(truth_st_shape.size() - 1);
  std::iota(group_dims.begin(), group_dims.end(), 0);

  std::vector<int64_t> &output_shape = shapes_[kIndex6];
  Tensor_t output(outputs[kIndex0], shapes_[kIndex6]);
  Eigen::TensorMap<Eigen::Tensor<float, 1, Eigen::RowMajor>> output_t(reinterpret_cast<float *>(outputs[kIndex0]->addr),
                                                                      output.NumElements());
  output_t.setZero();
  std::vector<int64_t> output_strides(output_shape.size());
  output_strides[output_shape.size() - 1] = 1;

  for (int d = output_shape.size() - 2; d >= 0; --d) {
    output_strides[d] = output_strides[d + 1] * output_shape[d + 1];
  }
  auto hypothesis_grouper = hypothesis.group(group_dims);
  auto truth_grouper = truth.group(group_dims);

  auto hypothesis_iter = hypothesis_grouper.begin();
  auto truth_iter = truth_grouper.begin();

  auto cmp = std::equal_to<T2>();
  while (hypothesis_iter != hypothesis_grouper.end() && truth_iter != truth_grouper.end()) {
    Group truth_i = *truth_iter;
    Group hypothesis_j = *hypothesis_iter;
    std::vector<int64_t> g_truth = truth_i.group();
    std::vector<int64_t> g_hypothesis = hypothesis_j.group();
    auto truth_seq = truth_i.values<T2>();
    auto hypothesis_seq = hypothesis_j.values<T2>();

    if (g_truth == g_hypothesis) {
      auto loc = std::inner_product(g_truth.begin(), g_truth.end(), output_strides.begin(), int64_t {0});
      output_t(loc) = LevenshteinDistance<T2>(
        std::vector<T2>(truth_seq.data(), truth_seq.data() + truth_seq.size()),
        std::vector<T2>(hypothesis_seq.data(), hypothesis_seq.data() + hypothesis_seq.size()), cmp);
      if (normalize_) {
        output_t(loc) /= truth_seq.size();
      }
      ++hypothesis_iter;
      ++truth_iter;
    } else if (g_truth > g_hypothesis) {  // zero-length truth
      auto loc = std::inner_product(g_hypothesis.begin(), g_hypothesis.end(), output_strides.begin(), int64_t{0});
      output_t(loc) = hypothesis_seq.size();
      if (normalize_ && output_t(loc) != 0.0f) {
        output_t(loc) = std::numeric_limits<float>::infinity();
      }
      ++hypothesis_iter;
    } else {  // zero-length hypothesis
      auto loc = std::inner_product(g_truth.begin(), g_truth.end(), output_strides.begin(), int64_t{0});
      output_t(loc) = (normalize_) ? 1.0 : truth_seq.size();
      ++truth_iter;
    }
  }
  UpdateResult<T2>(hypothesis_grouper, truth_grouper, hypothesis_iter, truth_iter, output_t, output_strides,
                   normalize_);
  return true;
}

std::vector<std::pair<KernelAttr, EditDistanceCpuKernelMod::EditDistanceLaunchFunc>>
  EditDistanceCpuKernelMod::func_list_ = {{KernelAttr()
                                             .AddInputAttr(kNumberTypeInt64)
                                             .AddInputAttr(kNumberTypeFloat32)
                                             .AddInputAttr(kNumberTypeInt64)
                                             .AddInputAttr(kNumberTypeInt64)
                                             .AddInputAttr(kNumberTypeFloat32)
                                             .AddInputAttr(kNumberTypeInt64)
                                             .AddOutputAttr(kNumberTypeFloat32),
                                           &EditDistanceCpuKernelMod::LaunchKernel<int64_t, float>}};

std::vector<KernelAttr> EditDistanceCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, EditDistanceLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EditDistance, EditDistanceCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

