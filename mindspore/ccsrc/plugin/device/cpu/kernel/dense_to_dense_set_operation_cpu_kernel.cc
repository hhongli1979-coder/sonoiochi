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

#include "plugin/device/cpu/kernel/dense_to_dense_set_operation_cpu_kernel.h"

#include <Eigen/Dense>
#include <algorithm>
#include <numeric>
#include <unsupported/Eigen/CXX11/Tensor>

#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kOutputNum = 3;
const uint32_t kInputNum = 2;
const uint32_t kInputX1 = 0;
const uint32_t kInputX2 = 1;
const uint32_t kOutput1 = 0;
const uint32_t kOutput2 = 1;
const uint32_t kOutput3 = 2;

#define DTOD_SET_OPE_COMPUTE_CASE(DTYPE, TYPE)    \
  case (DTYPE): {                                 \
    result = LaunchKernel<TYPE>(inputs, outputs); \
    break;                                        \
  }

#define T_flat                                                              \
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, \
                   Eigen::Aligned>
#define Int64_matrix                                                 \
  Eigen::TensorMap<                                                  \
      Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, \
      Eigen::Aligned>
#define Int64_flat                                                   \
  Eigen::TensorMap<                                                  \
      Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, \
      Eigen::Aligned>

const std::vector<size_t> Strides(const std::vector<size_t> &shape) {
  std::vector<size_t> result(shape.size());
  size_t product = 1;
  for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
    result[i] = product;
    product *= shape[i];
  }
  return result;
}

bool GroupShape(const std::vector<size_t> &input_shape,
                std::vector<size_t> &grouped_shape) {
  if (input_shape.size() < 2) {
    return false;
  }
  grouped_shape.assign(input_shape.begin(), input_shape.end() - 1);
  return true;
}

bool CheckShapesMatch(const std::vector<size_t> &shape1,
                      const std::vector<size_t> &shape2) {
  if (shape1.size() != shape2.size()) {
    return false;
  }
  for (size_t i = 0; i < shape1.size(); i++) {
    if (shape1[i] != shape2[i]) return false;
  }
  return true;
}

bool GroupShapeFromInputs(const std::vector<size_t> &shape1,
                          const std::vector<size_t> &shape2,
                          std::vector<size_t> &group_shape) {
  std::vector<size_t> group_shape_1;
  MS_EXCEPTION_IF_CHECK_FAIL(GroupShape(shape1, group_shape_1),
                             "Shape rank is less than 2");
  std::vector<size_t> group_shape_2;
  MS_EXCEPTION_IF_CHECK_FAIL(GroupShape(shape2, group_shape_2),
                             "Shape rank is less than 2");
  MS_EXCEPTION_IF_CHECK_FAIL(CheckShapesMatch(group_shape_1, group_shape_2),
                             "Two shapes mismatch with each other.");
  group_shape.assign(group_shape_1.begin(), group_shape_1.end());
  return true;
}

void PopulateGroupIndices(const int64_t flat_group_index,
                          const std::vector<size_t> &group_shape,
                          std::vector<size_t> &group_indices) {
  group_indices.clear();
  int64_t running_flat_group_index = flat_group_index;
  for (int64_t group_dim_index = static_cast<int64_t>(group_shape.size()) - 1;
       group_dim_index >= 0; --group_dim_index) {
    const auto group_dim = group_shape[group_dim_index];
    group_indices.insert(group_indices.begin(),
                         running_flat_group_index % group_dim);
    running_flat_group_index /= group_dim;
  }
}
}  // namespace

template <typename T>
bool PopulateFromDenseGroup(kernel::AddressPtr input, const size_t last_dim,
                            const std::vector<size_t> &input_strides,
                            const std::vector<size_t> &group_indices,
                            std::set<T> &result) {
  MS_EXCEPTION_IF_CHECK_FAIL(
      group_indices.size() == input_strides.size() - 1,
      "group_indices size is not equal to  input_strides.size-1 ");
  result.clear();
  auto data_ptr = reinterpret_cast<T *>(input->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> dsize(input->size / sizeof(T));
  T_flat input_flat(data_ptr, dsize);
  const auto start = std::inner_product(
      group_indices.begin(), group_indices.end(), input_strides.begin(), 0UL);
  const auto end = start + last_dim;
  for (size_t i = start; i < end; ++i) {
    result.insert(input_flat(i));
  }
  return true;
}

void DenseToDenseSetOperationCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  node_ptr_ = kernel_node;
  auto x1_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputX1);
  auto x2_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputX2);
  MS_EXCEPTION_IF_CHECK_FAIL(x1_dtype == x2_dtype,
                             "The type of input x1 must be the same as x2");
  std::string set_operation_str =
      common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "set_operation");
  std::transform(set_operation_str.begin(), set_operation_str.end(),
                 set_operation_str.begin(), ::tolower);
  if ("a-b" == set_operation_str) {
    set_operation_ = A_MINUS_B;
  } else if ("b-a" == set_operation_str) {
    set_operation_ = B_MINUS_A;
  } else if ("intersection" == set_operation_str) {
    set_operation_ = INTERSECTION;
  } else if ("union" == set_operation_str) {
    set_operation_ = UNION;
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "," << set_operation_str
                      << " is an invalid set_operation.";
  }
}

bool DenseToDenseSetOperationCpuKernelMod::Launch(
    const std::vector<AddressPtr> &inputs,
    const std::vector<AddressPtr> &workspace,
    const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  auto data_type = AnfAlgo::GetInputDeviceDataType(node_ptr_, kInputX1);
  bool result = false;
  switch (data_type) {
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt8, int8_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt16, int16_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt32, int32_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt64, int64_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeUInt8, uint8_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeUInt16, uint16_t)
    default:
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of input "
                        << TypeIdToType(data_type)->ToString()
                        << " not support.";
  }
  return result;
}

template <typename T>
void DenseToDenseSetOperationCpuKernelMod::ApplySetOperation(
    const std::set<T> &set1, const std::set<T> &set2, std::set<T> &result) {
  switch (set_operation_) {
    case A_MINUS_B:
      std::set_difference(set1.begin(), set1.end(), set2.begin(), set2.end(),
                          std::inserter(result, result.begin()));
      break;
    case B_MINUS_A:
      std::set_difference(set2.begin(), set2.end(), set1.begin(), set1.end(),
                          std::inserter(result, result.begin()));
      break;
    case INTERSECTION:
      std::set_intersection(set1.begin(), set1.end(), set2.begin(), set2.end(),
                            std::inserter(result, result.begin()));
      break;
    case UNION:
      std::set_union(set1.begin(), set1.end(), set2.begin(), set2.end(),
                     std::inserter(result, result.begin()));
      break;
  }
}

template <typename T>
bool DenseToDenseSetOperationCpuKernelMod::OutputSparseTensor(
    const std::vector<kernel::AddressPtr> &inputs,
    const std::vector<kernel::AddressPtr> &outputs,
    const std::vector<size_t> &output_shape, const size_t num_values,
    const std::map<std::vector<size_t>, std::set<T>> &sets) {
  auto out_indices_ptr = reinterpret_cast<int64_t *>(outputs[kOutput1]->addr);
  auto out_values_ptr = reinterpret_cast<T *>(outputs[kOutput2]->addr);
  auto out_shape_ptr = reinterpret_cast<int64_t *>(outputs[kOutput3]->addr);
  size_t output_shape_size = output_shape.size();
  std::vector<std::vector<size_t>> infer_shape = {
      {num_values, output_shape_size}, {num_values}, {output_shape_size}};
  std::vector<TypeId> infer_type(kOutputNum);
  for (size_t i = 0; i < kOutputNum; i++) {
    infer_type[i] = AnfAlgo::GetOutputDeviceDataType(node_ptr_, i);
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(infer_type, infer_shape,
                                              node_ptr_.get());
  Eigen::DSizes<Eigen::DenseIndex, 2> out_indices_dsize(num_values,
                                                        output_shape_size);
  Eigen::DSizes<Eigen::DenseIndex, 1> out_values_dsize(num_values);
  Eigen::DSizes<Eigen::DenseIndex, 1> out_shape_dsize(output_shape_size);
  Int64_matrix out_indices_mat(out_indices_ptr, out_indices_dsize);
  T_flat out_values_flat(out_values_ptr, out_values_dsize);
  Int64_flat out_shape_flat(out_shape_ptr, out_shape_dsize);
  int64_t value_index = 0;
  for (auto it = sets.begin(); it != sets.end(); ++it) {
    const auto &group_indices = it->first;
    MS_EXCEPTION_IF_CHECK_FAIL(group_indices.size() == output_shape.size() - 1,
                               "Invalid number of indices.");
    const auto &set = it->second;
    int64_t group_value_index = 0;
    for (auto value = set.begin(); value != set.end();
         ++value, ++value_index, ++group_value_index) {
      for (size_t i = 0; i < group_indices.size(); ++i) {
        out_indices_mat(value_index, i) = group_indices[i];
      }
      out_indices_mat(value_index, group_indices.size()) = group_value_index;
      out_values_flat(value_index) = *value;
    }
  }
  for (size_t i = 0; i < output_shape_size; ++i) {
    out_shape_flat(i) = output_shape[i];
  }
  return true;
}

template <typename T>
bool DenseToDenseSetOperationCpuKernelMod::LaunchKernel(
    const std::vector<kernel::AddressPtr> &inputs,
    const std::vector<kernel::AddressPtr> &outputs) {
  std::vector<size_t> group_shape;
  const auto shape1 = AnfAlgo::GetInputDeviceShape(node_ptr_, kInputX1);
  const auto shape2 = AnfAlgo::GetInputDeviceShape(node_ptr_, kInputX2);
  MS_EXCEPTION_IF_CHECK_FAIL(GroupShapeFromInputs(shape1, shape2, group_shape),
                             "Create group shape error.");
  const auto set1_strides = Strides(shape1);
  const auto set2_strides = Strides(shape2);
  std::map<std::vector<size_t>, std::set<T>> group_sets;
  size_t num_result_values = 0;
  size_t max_set_size = 0;
  int64_t num_elements = std::accumulate(group_shape.begin(), group_shape.end(),
                                         1L, std::multiplies<int64_t>());
  std::set<T> set1_group_set;
  std::set<T> set2_group_set;
  std::vector<size_t> group_indices;
  for (int64_t flat_group_index = 0; flat_group_index < num_elements;
       ++flat_group_index) {
    PopulateGroupIndices(flat_group_index, group_shape, group_indices);
    MS_EXCEPTION_IF_CHECK_FAIL(
        PopulateFromDenseGroup<T>(inputs[kInputX1], shape1.back(), set1_strides,
                                  group_indices, set1_group_set),
        "PopulateFromDenseGroup set1 compute failed");
    MS_EXCEPTION_IF_CHECK_FAIL(
        PopulateFromDenseGroup<T>(inputs[kInputX2], shape2.back(), set2_strides,
                                  group_indices, set2_group_set),
        "PopulateFromDenseGroup set2 compute failed");
    std::set<T> group_set;
    ApplySetOperation(set1_group_set, set2_group_set, group_set);
    if (!group_set.empty()) {
      group_sets[group_indices] = group_set;
      size_t set_size = group_set.size();
      if (set_size > max_set_size) {
        max_set_size = set_size;
      }
      num_result_values += set_size;
    }
  }
  group_shape.push_back(max_set_size);
  return OutputSparseTensor<T>(inputs, outputs, group_shape, num_result_values,
                               group_sets);
}

std::vector<KernelAttr> DenseToDenseSetOperationCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {
      KernelAttr()
          .AddInputAttr(kNumberTypeInt8)
          .AddInputAttr(kNumberTypeInt8)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeInt8)
          .AddOutputAttr(kNumberTypeInt64),
      KernelAttr()
          .AddInputAttr(kNumberTypeInt16)
          .AddInputAttr(kNumberTypeInt16)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeInt16)
          .AddOutputAttr(kNumberTypeInt64),
      KernelAttr()
          .AddInputAttr(kNumberTypeInt32)
          .AddInputAttr(kNumberTypeInt32)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeInt32)
          .AddOutputAttr(kNumberTypeInt64),
      KernelAttr()
          .AddInputAttr(kNumberTypeInt64)
          .AddInputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeInt64),
      KernelAttr()
          .AddInputAttr(kNumberTypeUInt8)
          .AddInputAttr(kNumberTypeUInt8)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeUInt8)
          .AddOutputAttr(kNumberTypeInt64),
      KernelAttr()
          .AddInputAttr(kNumberTypeUInt16)
          .AddInputAttr(kNumberTypeUInt16)
          .AddOutputAttr(kNumberTypeInt64)
          .AddOutputAttr(kNumberTypeUInt16)
          .AddOutputAttr(kNumberTypeInt64)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, DenseToDenseSetOperation,
                      DenseToDenseSetOperationCpuKernelMod);

}  // namespace kernel
}  // namespace mindspore