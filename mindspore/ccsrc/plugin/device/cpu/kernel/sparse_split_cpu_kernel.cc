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

#include "plugin/device/cpu/kernel/sparse_split_cpu_kernel.h"

#include <iostream>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <algorithm>
#include <numeric>
#include "utils/ms_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {

const std::uint32_t SparseSplitInputnum{4};

static inline int GetSliceIndex(const int dim, const int split_size, const int residual) {
  if (residual == 0) return dim / split_size;
  const int offset = residual * (split_size + 1);
  if (dim < offset) {
    return dim / (split_size + 1);
  } else {
    return residual + ((dim - offset) / split_size);
  }
}

static inline int GetDimensionInSlice(const int dim, const int split_size, const int residual) {
  if (residual == 0) return dim % split_size;
  const int offset = residual * (split_size + 1);
  if (dim < offset) {
    return dim % (split_size + 1);
  } else {
    return (dim - offset) % split_size;
  }
}

static inline int GetSliceShape(const int slice_index, const int split_size, const int residual) {
  if (residual == 0) return split_size;
  if (slice_index < residual) {
    return split_size + 1;
  } else {
    return split_size;
  }
}

std::pair<bool, size_t> DynamicMatchKernelAttr(const KernelAttr &kernel_attr,
                                               const std::vector<KernelAttr> &kernel_attr_list) {
  if (kernel_attr.GetAllSame()) {
    return std::make_pair(false, 0);
  }
  auto input_num = kernel_attr.GetInputSize();
  auto output_num = kernel_attr.GetOutputSize();

  for (size_t index = 0; index < kernel_attr_list.size(); ++index) {
    const auto &cur_kernel_attr = kernel_attr_list[index];
    auto cur_input_num = cur_kernel_attr.GetInputSize();
    auto cur_output_num = cur_kernel_attr.GetOutputSize();
    if (cur_input_num == 0 || cur_output_num == 0) {
      continue;
    }
    if (!cur_kernel_attr.GetAllSame() && (input_num % cur_input_num != 0 || output_num % cur_output_num != 0)) {
      continue;
    }
    int input_times = input_num / cur_input_num;
    int output_times = output_num / cur_output_num;
    bool mis_match = false;
    for (size_t i = 0; i < input_num; ++i) {
      auto dtype = cur_kernel_attr.GetInputAttr(cur_kernel_attr.GetAllSame() ? 0 : i / input_times).first;
      auto format = cur_kernel_attr.GetInputAttr(cur_kernel_attr.GetAllSame() ? 0 : i / input_times).second;
      if (kernel_attr.GetInputAttr(i).first != dtype || kernel_attr.GetInputAttr(i).second != format) {
        mis_match = true;
        break;
      }
    }
    if (mis_match) {
      continue;
    }
    for (size_t i = 0; i < output_num; ++i) {
      auto dtype = cur_kernel_attr.GetOutputAttr(cur_kernel_attr.GetAllSame() ? 0 : i / output_times).first;
      auto format = cur_kernel_attr.GetOutputAttr(cur_kernel_attr.GetAllSame() ? 0 : i / output_times).second;
      if (kernel_attr.GetOutputAttr(i).first != dtype || kernel_attr.GetOutputAttr(i).second != format) {
        mis_match = true;
        break;
      }
    }
    if (!mis_match) {
      return std::make_pair(true, index);
    }
  }
  return std::make_pair(false, 0);
}

}  // namespace

template <typename T>
bool SparseSplitCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &workspace,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  const int64_t split_dim = split_dim_;
  const int64_t num_split = num_split_;
  const size_t output_num = LongToSize(num_split * 3);

  auto in_indices_ptr = reinterpret_cast<int64_t *>(inputs[kIndex1]->addr);
  auto in_values_ptr = reinterpret_cast<T *>(inputs[kIndex2]->addr);
  auto in_shape_ptr = reinterpret_cast<int64_t *>(inputs[kIndex3]->addr);

  const auto in_indices_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex1);
  const auto in_values_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex2);
  const auto in_shape_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex3);

  std::vector<Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>>
    output_indices_t;
  std::vector<Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>>
    output_values_t;
  std::vector<Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>>
    output_shapes_t;

  output_indices_t.reserve(num_split);
  output_values_t.reserve(num_split);
  output_shapes_t.reserve(num_split);

  Eigen::DSizes<Eigen::DenseIndex, 2> in_indices_dsize(in_indices_shape[0], in_indices_shape[1]);
  Eigen::DSizes<Eigen::DenseIndex, 1> in_values_dsize(in_values_shape[0]);
  Eigen::DSizes<Eigen::DenseIndex, 1> in_shape_dsize(in_shape_shape[0]);

  Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> input_indices_t(
    in_indices_ptr, in_indices_dsize);
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> input_values_t(
    in_values_ptr, in_values_dsize);
  Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> input_shape_t(
    in_shape_ptr, in_shape_dsize);

  const int num_dim = SizeToInt(in_shape_shape[0]);
  const int split_dim_size = input_shape_t(split_dim);

  MS_EXCEPTION_IF_CHECK_FAIL(num_split >= 1 && num_split <= split_dim_size,
                             "Input num_split should be between 1 and the splitting dimension size");
  MS_EXCEPTION_IF_CHECK_FAIL(split_dim >= 0 && split_dim < num_dim,
                             "Input split_dim should be between 0 and split dimension");

  const int split_size = split_dim_size / num_split;
  const int residual = split_dim_size % num_split;

  MS_EXCEPTION_IF_CHECK_FAIL(split_size > 0, "Split size must be greater than 0");

  size_t total = in_indices_shape[0];

  std::vector<int64_t> num_values(num_split, 0);
  std::vector<std::pair<int64_t, int64_t>> values_inserted_in_slice_index(total);

  for (size_t i = 0; i < total; ++i) {
    const int dim = input_indices_t(i, split_dim);
    MS_EXCEPTION_IF_CHECK_FAIL(dim >= 0, "Split dim  must be greater than or equal to 0");
    int slice_index = GetSliceIndex(dim, split_size, residual);
    values_inserted_in_slice_index[i] = std::make_pair(slice_index, num_values[slice_index]++);
  }

  std::vector<std::vector<size_t>> infer_shape(output_num);
  std::vector<TypeId> infer_type(output_num);

  for (int i = 0; i < num_split; ++i) {
    auto out_indices_ptr = reinterpret_cast<int64_t *>(outputs[i]->addr);
    auto out_values_ptr = reinterpret_cast<T *>(outputs[num_split + i]->addr);
    auto out_shape_ptr = reinterpret_cast<int64_t *>(outputs[num_split * 2 + i]->addr);

    Eigen::DSizes<Eigen::DenseIndex, 2> out_indices_dsize(num_values[i], num_dim);
    Eigen::DSizes<Eigen::DenseIndex, 1> out_values_dsize(num_values[i]);
    Eigen::DSizes<Eigen::DenseIndex, 1> out_shape_dsize(num_dim);

    Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> out_indice_mat(
      out_indices_ptr, out_indices_dsize);
    Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> out_value_flat(
      out_values_ptr, out_values_dsize);
    Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> out_shape_flat(
      out_shape_ptr, out_shape_dsize);

    infer_shape[i] = {LongToSize(num_values[i]), IntToSize(num_dim)};
    infer_shape[num_split + i] = {LongToSize(num_values[i])};
    infer_shape[num_split * 2 + i] = {IntToSize(num_dim)};

    std::copy(in_shape_ptr, in_shape_ptr + inputs[kIndex3]->size, out_indices_ptr);
    const int size = GetSliceShape(i, split_size, residual);
    out_shape_flat(split_dim) = size;

    output_indices_t.emplace_back(out_indice_mat);
    output_values_t.emplace_back(out_value_flat);
    output_shapes_t.emplace_back(out_shape_flat);
  }
  for (size_t i = 0; i < output_num; i++) {
    infer_type[i] = AnfAlgo::GetOutputDeviceDataType(node_ptr_, i);
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(infer_type, infer_shape, node_ptr_.get());

  for (size_t i = 0; i < total; ++i) {
    const int64_t slice_index = values_inserted_in_slice_index[i].first;
    const int64_t slice_dim = values_inserted_in_slice_index[i].second;
    output_values_t[slice_index](slice_dim) = input_values_t(i);
    for (int j = 0; j < num_dim; ++j) {
      const int64_t original_dim = input_indices_t(i, j);
      MS_EXCEPTION_IF_CHECK_FAIL(original_dim >= 0, "Split original_dim must be greater than or equal to 0");
      output_indices_t[slice_index](slice_dim, j) =
        (j == split_dim) ? GetDimensionInSlice(original_dim, split_size, residual) : original_dim;
    }
  }
  return true;
}

bool SparseSplitCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs) {
  auto in_split_dim_ptr = reinterpret_cast<int64_t *>(inputs[kIndex0]->addr);
  split_dim_ = (*reinterpret_cast<int64_t *>(in_split_dim_ptr));
  return kernel_func_(this, inputs, workspace, outputs);
}

void SparseSplitCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_ptr_ = kernel_node;
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  num_split_ = LongToSize(common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "num_split"));
  if (num_split_ == 0) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the 'num_split' should be positive int, but got 0.";
  }

  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, SparseSplitInputnum, kernel_name_);
  CHECK_KERNEL_INPUTS_NUM(output_num, LongToSize(num_split_ * 3), kernel_name_);

  const auto in_split_dim_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex0);
  const auto in_indices_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex1);
  const auto in_values_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex2);
  const auto in_shape_shape = AnfAlgo::GetInputDeviceShape(node_ptr_, kIndex3);

  MS_EXCEPTION_IF_CHECK_FAIL((in_split_dim_shape.size() < 1 || (in_split_dim_shape.size() == 1 && in_split_dim_shape[0] == 1)),
                             "Get input_0 must be a scalar");
  MS_EXCEPTION_IF_CHECK_FAIL(in_indices_shape.size() == 2, "Get input indices must be a Matrix");
  MS_EXCEPTION_IF_CHECK_FAIL(in_values_shape.size() == 1, "Get input values must be a Vector");
  MS_EXCEPTION_IF_CHECK_FAIL(in_shape_shape.size() == 1, "Get input shape must be a Vector");

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::tuple<KernelAttr, SparseSplitFunc, InitIOFunc> &tuple_item) { return std::get<0>(tuple_item); });
  auto [is_match, index] = DynamicMatchKernelAttr(kernel_attr, support_list);
  if (!is_match) {
    MS_LOG(EXCEPTION) << "SparseSplit does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = std::get<1>(func_list_[index]);
  const size_t kTwoIdx = 2;
  init_io_func_ = std::get<kTwoIdx>(func_list_[index]);
}

template <typename T>
void SparseSplitCpuKernelMod::InitIOSize(const CNodePtr &kernel_node) {
  NativeCpuKernelMod::InitInputOutputSize(kernel_node);
  (void)workspace_size_list_.emplace_back((sizeof(int64_t *) * num_split_));
  (void)workspace_size_list_.emplace_back((sizeof(T *) * num_split_));
  (void)workspace_size_list_.emplace_back((sizeof(int64_t *) * num_split_));
}

std::vector<std::tuple<KernelAttr, SparseSplitCpuKernelMod::SparseSplitFunc, SparseSplitCpuKernelMod::InitIOFunc>>
  SparseSplitCpuKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt8)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<int8_t>, &SparseSplitCpuKernelMod::InitIOSize<int8_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt8)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt8)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<uint8_t>, &SparseSplitCpuKernelMod::InitIOSize<uint8_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<int16_t>, &SparseSplitCpuKernelMod::InitIOSize<int16_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<uint16_t>, &SparseSplitCpuKernelMod::InitIOSize<uint16_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<int32_t>, &SparseSplitCpuKernelMod::InitIOSize<int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<uint32_t>, &SparseSplitCpuKernelMod::InitIOSize<uint32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<int64_t>, &SparseSplitCpuKernelMod::InitIOSize<int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeUInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeUInt64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<uint64_t>, &SparseSplitCpuKernelMod::InitIOSize<uint64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<Eigen::half>, &SparseSplitCpuKernelMod::InitIOSize<Eigen::half>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<float>, &SparseSplitCpuKernelMod::InitIOSize<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<double>, &SparseSplitCpuKernelMod::InitIOSize<double>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeBool)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeBool)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<bool>, &SparseSplitCpuKernelMod::InitIOSize<bool>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeComplex64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex64)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<std::complex<float>>,
     &SparseSplitCpuKernelMod::InitIOSize<std::complex<float>>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeComplex128)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeComplex128)
       .AddOutputAttr(kNumberTypeInt64),
     &SparseSplitCpuKernelMod::LaunchKernel<std::complex<double>>,
     &SparseSplitCpuKernelMod::InitIOSize<std::complex<double>>}};

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseSplit, SparseSplitCpuKernelMod);

}  // namespace kernel
}  // namespace mindspore
