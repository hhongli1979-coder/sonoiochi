/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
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

#include "plugin/device/cpu/kernel/dense_to_sparse_set_operation_cpu_kernel.h"
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <algorithm>
#include <numeric>
#include <iostream>
#include "utils/ms_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kOutputNum = 3;
const uint32_t kInputNum = 4;
const uint32_t kInputX1 = 0;
const uint32_t kInputX2Indices = 1;
const uint32_t kInputX2Values = 2;
const uint32_t kInputX2Shape = 3;
const uint32_t kOutput1 = 0;
const uint32_t kOutput2 = 1;
const uint32_t kOutput3 = 2;

#define DTOD_SET_OPE_COMPUTE_CASE(DTYPE, TYPE)    \
  case (DTYPE): {                                 \
    result = LaunchKernel<TYPE>(inputs, outputs); \
    break;                                        \
  }

const std::vector<size_t> Strides(const std::vector<size_t> &shape) {
  std::vector<size_t> result(shape.size());
  size_t product = 1;
  for (size_t i = shape.size() - 1; i >= 0; --i) {
    result[i] = product;
    product *= shape[i];
  }
  return result;
}

bool GroupShape(const std::vector<size_t> &input_shape, std::vector<size_t> &grouped_shape) {
  if (input_shape.size() < 2) {
    return false;
  }
  grouped_shape.assign(input_shape.begin(), input_shape.end() - 1);
  return true;
}

bool CheckShapesMatch(const std::vector<size_t> &shape1, const std::vector<size_t> &shape2) {
  std::cout<< "match1:" << shape1.size() << shape2.size()<<std::endl;
  if (shape1.size() != shape2.size()) {
    
    return false;
  }
  for (size_t i = 0; i < shape1.size(); i++) {
    std::cout<< "match2:" << shape1[i] << shape2[i]<<std::endl;
    if (shape1[i] != shape2[i]) return false;
  }
  return true;
}

bool GroupShapeFromInputs(const std::vector<size_t> &shape1, const std::vector<size_t> &shape2,
                          std::vector<size_t> &group_shape) {
  std::vector<size_t> group_shape_1;
  if (!GroupShape(shape1, group_shape_1)) {
    MS_EXCEPTION(ValueError)
        << "For DenseToDenseSerOperation, "
        << "the shape rank of input x1 must be at least 2, "
        << "but got " << shape1.size();
  }
  //MS_EXCEPTION_IF_CHECK_FAIL(GroupShape(shape1, group_shape_1), "Shape rank is less than 2");
  std::vector<size_t> group_shape_2;
  if (!GroupShape(shape2, group_shape_2)) {
    MS_EXCEPTION(ValueError)
        << "For DenseToDenseSerOperation, "
        << "the shape rank of input x2 must be at least 2, "
        << "but got " << shape2.size();
  }
  //MS_EXCEPTION_IF_CHECK_FAIL(GroupShape(shape2, group_shape_2), "Shape rank is less than 2");
  if (!CheckShapesMatch(group_shape_1, group_shape_2)) {
    MS_EXCEPTION(ValueError)
        << "For DenseToDenseSerOperation, "
        << "the shapes of the first n-1 dimensions of x1 and x2 must be equal, "
        << "but different group shapes were obtained";
  }
  //MS_EXCEPTION_IF_CHECK_FAIL(CheckShapesMatch(group_shape_1, group_shape_2), "Two shapes mismatch with each other.");
  group_shape.assign(group_shape_1.begin(), group_shape_1.end());
  return true;
}

// Split `flat_group_index` into separate dimensions based on `group_shape`.
void PopulateGroupIndices(const int64_t flat_group_index, const std::vector<size_t> &group_shape,
                          std::vector<size_t> &group_indices) {
  group_indices.clear();
  int64_t running_flat_group_index = flat_group_index;
  for (size_t group_dim_index = group_shape.size() - 1; group_dim_index >= 0;
       --group_dim_index) {
    const auto group_dim = group_shape[group_dim_index];
    group_indices.insert(group_indices.begin(), running_flat_group_index % group_dim);
    running_flat_group_index /= group_dim;
  }
}

}  // namespace

template <typename T>
bool PopulateFromDenseGroup(kernel::AddressPtr input, const size_t last_dim, const std::vector<size_t> &input_strides,
                            const std::vector<size_t> &group_indices, std::set<T> &result) {
  if (group_indices.size() != input_strides.size() - 1) {
    MS_EXCEPTION(ValueError)
        << "For DenseToDenseSerOperation, "
        << "group_indices size must be equal to input_strides size 1 " << input_strides.size() - 1 
        << ", but got " << group_indices.size();
  }
  // MS_EXCEPTION_IF_CHECK_FAIL(group_indices.size() == input_strides.size() - 1,
  //                            "for DenseToSparseSetOperation, group_indices size must be equal to input_strides.size-1 ");
  result.clear();
  auto data_ptr = reinterpret_cast<T *>(input->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> dsize(input->size);
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> input_flat(data_ptr, dsize);
  const auto start = std::inner_product(group_indices.begin(), group_indices.end(), input_strides.begin(), 0UL);
  // auto input_shape = input_tensor->GetTensorShape();
  const auto end = start + last_dim;
  for (size_t i = start; i < end; ++i) {
    result.insert(input_flat(i));
  }
  return true;
}

template <typename T>
bool PopulateFromSparse(kernel::AddressPtr input, const size_t start, 
                            const size_t last_dim, std::set<T> &result) {
  result.clear();
  auto data_ptr = reinterpret_cast<T *>(input->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> dsize(input->size);
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> input_flat(data_ptr, dsize);
  const auto end = start + last_dim;
  for (size_t i = start; i < end; ++i) {
    result.insert(input_flat(i));
  }
  return true;
}

bool pred(const size_t a, const int64_t b) {

  if (a == static_cast<const size_t>(b) )
    return true;
  return false;
}
//bool equal(engin::TensorMap indices_i,  )
bool SparseStride(kernel::AddressPtr indices, int64_t num_elements, std::vector<size_t> group_shape, 
                  std::vector<size_t> &result, int64_t set2_nums, int64_t set2_dim) {
  
  std::vector<size_t> group_indices;
  auto indices_ptr = reinterpret_cast<int64_t *>(indices->addr);
  //Eigen::DSizes<Eigen::DenseIndex, 1> dsize(static_cast<const size_t>(set2_nums),static_cast<const size_t>(set2_dim));
  //auto dsize = indices_ptr->size;
  Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor>, Eigen::Aligned> indices_flat(indices_ptr, set2_nums, set2_dim);
  result.clear();
  int64_t i = 0;
  int64_t j = 0;
  size_t num = 0;
  while(i < num_elements && j < (static_cast<const int64_t>(indices_flat.size()))) {
    PopulateGroupIndices(i, group_shape, group_indices);
    if (std::equal(group_indices.begin(), group_indices.end(), &indices_flat(j,0), pred)){
      num++;
      j++;
    } else{
      result.push_back(num);
      num = 0;
      i++;
    }
  }
  while(i<num_elements) {
    result.push_back(0);
    i++;
  }
  return true;
}

bool DenseToSparseSetOperationCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs,
                                                  const std::vector<AddressPtr> &workspace,
                                                  const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  auto data_type = AnfAlgo::GetInputDeviceDataType(node_ptr, kInputX1);
  bool result = false;
  switch (data_type) {
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt8, int8_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt16, int16_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt32, int32_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeInt64, int64_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeUInt8, uint8_t)
    DTOD_SET_OPE_COMPUTE_CASE(kNumberTypeUInt16, uint16_t)
    default:
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of input " << TypeIdToType(data_type)->ToString()
                        << " not support.";
  }
  return result;
}

template <typename T>
void DenseToSparseSetOperationCpuKernelMod::ApplySetOperation(const std::set<T> &set1, const std::set<T> &set2,
                                                             std::set<T> &result) {
  switch (set_operation_) {
    case A_MINUS_B:
      std::set_difference(set1.begin(), set1.end(), set2.begin(), set2.end(), std::inserter(result, result.begin()));
      break;
    case B_MINUS_A:
      std::set_difference(set2.begin(), set2.end(), set1.begin(), set1.end(), std::inserter(result, result.begin()));
      break;
    case INTERSECTION:
      std::set_intersection(set1.begin(), set1.end(), set2.begin(), set2.end(), std::inserter(result, result.begin()));
      break;
    case UNION:
      std::set_union(set1.begin(), set1.end(), set2.begin(), set2.end(), std::inserter(result, result.begin()));
      break;
  }
}

template <typename T>
bool DenseToSparseSetOperationCpuKernelMod::OutputSparseTensor(const std::vector<kernel::AddressPtr> &inputs,
                                                              const std::vector<kernel::AddressPtr> &outputs,
                                                              const std::vector<size_t> &output_shape,
                                                              const size_t num_values,
                                                              const std::map<std::vector<size_t>, std::set<T>> &sets) {
  auto out_indices_ptr = reinterpret_cast<int64_t *>(outputs[kOutput1]->addr);
  auto out_values_ptr = reinterpret_cast<T *>(outputs[kOutput2]->addr);
  auto out_shape_ptr = reinterpret_cast<int64_t *>(outputs[kOutput3]->addr);

  size_t output_shape_size = output_shape.size();

  std::vector<std::vector<size_t>> infer_shape = {{num_values, output_shape_size}, {num_values}, {output_shape_size}};
  std::vector<TypeId> infer_type(kOutputNum);
  for (size_t i = 0; i < kOutputNum; i++) {
    infer_type[i] = AnfAlgo::GetOutputDeviceDataType(node_ptr, i);
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(infer_type, infer_shape, node_ptr.get());

  Eigen::DSizes<Eigen::DenseIndex, 2> out_indices_dsize(num_values, output_shape_size);
  Eigen::DSizes < Eigen::DenseIndex, 1 > out_values_dsize(num_values);
  Eigen::DSizes<Eigen::DenseIndex, 1> out_shape_dsize(output_shape_size);
  Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> out_indices_mat(
    out_indices_ptr, out_indices_dsize);
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> out_values_flat(
    out_values_ptr, out_values_dsize);
  Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> out_shape_flat(
    out_shape_ptr, out_shape_dsize);

  // For each set, write its indices and values to output tensors.
  int64_t value_index = 0;
  for (auto it = sets.begin(); it != sets.end(); ++it) {
    const auto &group_indices = it->first;
    if (group_indices.size() != output_shape.size() - 1) {
      MS_EXCEPTION(ValueError)
          << "For DenseToDenseSerOperation, "
          << "group_indices size must be equal to output_strides size - 1 " << output_shape.size() - 1 
          << ", but got " << group_indices.size();
    }
    // MS_EXCEPTION_IF_CHECK_FAIL(group_indices.size() == output_shape.size() - 1, "Invalid number of indices.");
    const auto &set = it->second;

    int64_t group_value_index = 0;
    for (auto value = set.begin(); value != set.end(); ++value, ++value_index, ++group_value_index) {
      // First n-1 dimensions are the group, last dimension is the position in
      // the set.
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
bool DenseToSparseSetOperationCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                        const std::vector<kernel::AddressPtr> &outputs) {
  std::vector<size_t> group_shape;
  const auto shape1 = AnfAlgo::GetInputDeviceShape(node_ptr, kInputX1);
  const auto set2_nums = static_cast<int64_t>(AnfAlgo::GetInputDeviceShape(node_ptr, kInputX2Values)[0]);
  const auto set2_dim = static_cast<int64_t>(shape1.size());
  auto shape2_ptr = reinterpret_cast<int64_t *>(inputs[kInputX2Shape]->addr);
  auto shape2_size = (inputs[kInputX2Shape]->size)/sizeof(int64_t);
  const std::vector<size_t> shape2(shape2_ptr, shape2_ptr+shape2_size);
  
  MS_EXCEPTION_IF_CHECK_FAIL(GroupShapeFromInputs(shape1, shape2, group_shape), "Create group shape error.");

  const auto set1_strides = Strides(shape1);
  std::map<std::vector<size_t>, std::set<T>> group_sets;
  size_t num_result_values = 0;
  size_t max_set_size = 0;

  int64_t num_elements = std::accumulate(group_shape.begin(), group_shape.end(), 1L, std::multiplies<int64_t>());
  std::vector<size_t> set2_set_sizes;
  MS_EXCEPTION_IF_CHECK_FAIL(SparseStride(inputs[kInputX2Indices], num_elements, group_shape, set2_set_sizes, set2_nums, set2_dim), "SparseStride compute failed");
  std::set<T> set1_group_set;
  std::set<T> set2_group_set;
  size_t set2_start = 0;
  std::vector<size_t> group_indices;
  for (int64_t flat_group_index = 0; flat_group_index < num_elements; ++flat_group_index) {
    PopulateGroupIndices(flat_group_index, group_shape, group_indices);
    MS_EXCEPTION_IF_CHECK_FAIL(
      PopulateFromDenseGroup<T>(inputs[kInputX1], shape1.back(), set1_strides, group_indices, set1_group_set),
      "PopulateFromDenseGroup set1 compute failed");
    MS_EXCEPTION_IF_CHECK_FAIL(
      PopulateFromSparse(inputs[kInputX2Values], set2_start, set2_set_sizes[flat_group_index], set2_group_set),
      "PopulateFromSparse set2 compute failed");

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
    set2_start += set2_set_sizes[flat_group_index];
  }

  group_shape.push_back(max_set_size);
  return OutputSparseTensor<T>(inputs, outputs, group_shape, num_result_values, group_sets);
}

void DenseToSparseSetOperationCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  node_ptr = kernel_node;
  // auto x1_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputX1);
  // auto x2_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputX2Values);

  std::string set_operation_str = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "set_operation");
  std::transform(set_operation_str.begin(), set_operation_str.end(), set_operation_str.begin(), ::tolower);
  validate_indices_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "validate_indices");
  if ("a-b" == set_operation_str) {
    set_operation_ = A_MINUS_B;
  } else if ("b-a" == set_operation_str) {
    set_operation_ = B_MINUS_A;
  } else if ("intersection" == set_operation_str) {
    set_operation_ = INTERSECTION;
  } else if ("union" == set_operation_str) {
    set_operation_ = UNION;
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "," << set_operation_str << " is an invalid set_operation.";
  }
}
std::vector<KernelAttr> DenseToSparseSetOperationCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt8)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt8)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt8)
                                                       .AddOutputAttr(kNumberTypeInt64),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt16)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt16)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt16)
                                                       .AddOutputAttr(kNumberTypeInt64),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt64),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeUInt8)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeUInt8)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeUInt8)
                                                       .AddOutputAttr(kNumberTypeInt64),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeUInt16)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeUInt16)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeUInt16)
                                                       .AddOutputAttr(kNumberTypeInt64)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, DenseToSparseSetOperation, DenseToSparseSetOperationCpuKernelMod);

}  // namespace kernel
}  // namespace mindspore