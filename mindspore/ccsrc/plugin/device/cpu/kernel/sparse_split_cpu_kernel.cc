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
#include <vector>

#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <algorithm>
#include <numeric>
#include "utils/ms_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
const char *kSparseSplit = "SparseSplit";
const std::uint32_t SparseSplitInputnum{4};
const std::int64_t paralled_data_num{2048};

#define SPARSE_SPLIT_COMPUTE_CASE(DTYPE, TYPE)    \
  case (DTYPE): {                                 \
    result = LaunchKernel<TYPE>(inputs, outputs); \
    break;                                        \
  }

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

}  // namespace

bool SparseSplitCpuKernelMod::ValidParam(const CpuKernelContext &ctx) {
  KERNEL_LOG_DEBUG("SparseSplit Start to execute ValidParam.");

  AttrValue *num_split = ctx.GetAttr("num_split");
  KERNEL_CHECK_NULLPTR(num_split, KERNEL_STATUS_PARAM_INVALID, "Get attr num_split failed.");
  num_split_ = num_split->GetInt();

  const uint32_t outputs_num = num_split_ * 3;
  KERNEL_CHECK_FALSE((ctx.GetOutputsSize() == outputs_num), KERNEL_STATUS_PARAM_INVALID,
                     "[%s] need [%u] outputs, but got [%u].", ctx.GetOpType().c_str(), outputs_num,
                     ctx.GetOutputsSize());
  for (uint32_t i = 0; i < outputs_num; ++i) {
    Tensor *output = ctx.Output(i);
    KERNEL_CHECK_NULLPTR(output, KERNEL_STATUS_INNER_ERROR, "[%s] get output[%u] failed.", ctx.GetOpType().c_str(), i);
  }
  Tensor *input_0 = ctx.Input(0);
  KERNEL_CHECK_FALSE(input_0->GetDataType() == DT_INT64, KERNEL_STATUS_PARAM_INVALID,
                     "Get input_0 type must be int64_t");
  KERNEL_CHECK_FALSE(input_0->NumElements() == 1, KERNEL_STATUS_PARAM_INVALID, "Get input_0 must be a scalar");
  split_dim_ = (*reinterpret_cast<int64_t *>(input_0->GetData()));

  Tensor *input_1 = ctx.Input(1);
  KERNEL_CHECK_FALSE(input_1->GetDataType() == DT_INT64, KERNEL_STATUS_PARAM_INVALID,
                     "Get input_1 type must be int64_t");
  KERNEL_CHECK_FALSE(IsMatrix(input_1->GetTensorShape()->GetDimSizes()), KERNEL_STATUS_PARAM_INVALID,
                     "Get input_1 must be a Matrix");

  Tensor *input_2 = ctx.Input(2);
  KERNEL_CHECK_FALSE(IsVector(input_2->GetTensorShape()->GetDimSizes()), KERNEL_STATUS_PARAM_INVALID,
                     "Get input_2 must be a Vector");

  Tensor *input_3 = ctx.Input(3);
  KERNEL_CHECK_FALSE(input_3->GetDataType() == DT_INT64, KERNEL_STATUS_PARAM_INVALID,
                     "Get input_3 type must be int64_t");
  KERNEL_CHECK_FALSE(IsVector(input_3->GetTensorShape()->GetDimSizes()), KERNEL_STATUS_PARAM_INVALID,
                     "Get input_3 must be a Vector");

  return true;
}

template <typename T>
bool SparseSplitCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  const int split_dim = split_dim_;
  const int num_split = num_split_;

  Tensor *input_indice = ctx.Input(1);
  Tensor *input_value = ctx.Input(2);
  Tensor *input_shape = ctx.Input(3);

  std::vector<typename TTypes<int64_t>::Matrix> output_indices_t;
  std::vector<typename TTypes<T>::Vec> output_values_t;
  std::vector<typename TTypes<int64_t>::Vec> output_shapes_t;

  output_indices_t.reserve(num_split);
  output_values_t.reserve(num_split);
  output_shapes_t.reserve(num_split);

  EigenTensor input_indice_tensor(input_indice, input_indice->GetData());
  EigenTensor input_value_tensor(input_value, input_value->GetData());
  EigenTensor input_shape_tensor(input_shape, input_shape->GetData());

  auto input_indices_t = input_indice_tensor.matrix<int64_t>();
  auto input_values_t = input_value_tensor.vec<T>();
  auto input_shape_t = input_shape_tensor.vec<int64_t>();

  const int num_dim = input_shape->GetTensorShape()->GetDimSize(0);
  const int split_dim_size = input_shape_t(split_dim);

  KERNEL_CHECK_FALSE(num_split >= 1 && num_split <= split_dim_size, KERNEL_STATUS_PARAM_INVALID,
                     "Input num_split should be between 1 and the splitting "
                     "dimension size [%d]",
                     split_dim_size);
  KERNEL_CHECK_FALSE(split_dim >= 0 && split_dim < num_dim, KERNEL_STATUS_PARAM_INVALID,
                     "Input split_dim should be between 0 and rank [%d]", num_dim);

  const int split_size = split_dim_size / num_split;
  const int residual = split_dim_size % num_split;

  KERNEL_CHECK_FALSE(split_size > 0, KERNEL_STATUS_PARAM_INVALID, "Split size must be greater than 0");

  int64_t total = input_indice->GetTensorShape()->GetDimSize(0);

  std::vector<int64_t> num_values(num_split, 0);
  std::vector<std::pair<int64_t, int64_t>> values_inserted_in_slice_index(total);

  for (int i = 0; i < input_indice->GetTensorShape()->GetDimSize(0); ++i) {
    const int dim = input_indices_t(i, split_dim);
    KERNEL_CHECK_FALSE(dim >= 0, KERNEL_STATUS_PARAM_INVALID, "Split dim  must be greater than or equal to 0");
    int slice_index = GetSliceIndex(dim, split_size, residual);
    values_inserted_in_slice_index[i] = std::make_pair(slice_index, num_values[slice_index]++);
  }

  for (int i = 0; i < num_split; ++i) {
    Tensor *output_indice = ctx.Output(i);
    Tensor *output_value = ctx.Output(num_split_ + i);
    Tensor *output_shape = ctx.Output(num_split_ * 2 + i);

    auto out_indices_shape = output_indice->GetTensorShape();
    auto out_values_shape = output_value->GetTensorShape();
    auto out_shape_shape = output_shape->GetTensorShape();

    out_indices_shape->SetDimSizes({num_values[i], num_dim});
    out_values_shape->SetDimSizes({num_values[i]});
    out_shape_shape->SetDimSizes({num_dim});

    EigenTensor out_indice_tensor(output_indice, output_indice->GetData());
    EigenTensor out_value_tensor(output_value, output_value->GetData());
    EigenTensor out_shape_tensor(output_shape, output_shape->GetData());

    auto out_indice_mat = out_indice_tensor.matrix<int64_t>();
    auto out_value_flat = out_value_tensor.flat<T>();
    auto out_shape_flat = out_shape_tensor.flat<int64_t>();

    std::copy(reinterpret_cast<int64_t *>(input_shape->GetData()),
              reinterpret_cast<int64_t *>(input_shape->GetData()) + input_shape->NumElements(),
              reinterpret_cast<int64_t *>(output_shape->GetData()));

    const int size = GetSliceShape(i, split_size, residual);
    out_shape_flat(split_dim) = size;

    output_indices_t.emplace_back(out_indice_mat);
    output_values_t.emplace_back(out_value_flat);
    output_shapes_t.emplace_back(out_shape_flat);
  }
  auto split_ope = [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int slice_index = values_inserted_in_slice_index[i].first;
      const int slice_dim = values_inserted_in_slice_index[i].second;
      output_values_t[slice_index](slice_dim) = input_values_t(i);
      for (int j = 0; j < num_dim; ++j) {
        const int64_t original_dim = input_indices_t(i, j);
        KERNEL_CHECK_FALSE(original_dim >= 0, KERNEL_STATUS_PARAM_INVALID,
                           "Split original_dim must be greater than or equal to 0");
        output_indices_t[slice_index](slice_dim, j) =
          (j == split_dim) ? GetDimensionInSlice(original_dim, split_size, residual) : original_dim;
      }
    }
  };
  if (total <= paralled_data_num) {
    split_ope(0, input_indice->GetTensorShape()->GetDimSize(0));
  } else {
    bool cores = CpuKernelUtils::GetCPUNum(ctx);
    int64_t per_unit_size = (total / std::min(std::max(1L, cores - 2L), total));
    bool ret = CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, split_ope);
    KERNEL_CHECK_FALSE((ret == true), KERNEL_STATUS_INNER_ERROR, "SparseSplit compute failed.");
  }

  return true;
}

bool SparseSplitCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs) {
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, SparseSplitInputnum, kDynamicOutput),
                      "SparseSplit check input and output number failed.");
  KERNEL_HANDLE_ERROR(ValidParam(ctx), "op sparse split vaild param error");
  KERNEL_LOG_DEBUG("Start to execute SparseSplit.");
  auto data_type = ctx.Input(2)->GetDataType();
  switch (data_type) {
    case DT_INT8:
      return DoCompute<int8_t>(ctx);
    case DT_UINT8:
      return DoCompute<uint8_t>(ctx);
    case DT_INT16:
      return DoCompute<int16_t>(ctx);
    case DT_UINT16:
      return DoCompute<uint16_t>(ctx);
    case DT_INT32:
      return DoCompute<int32_t>(ctx);
    case DT_UINT32:
      return DoCompute<uint32_t>(ctx);
    case DT_INT64:
      return DoCompute<int64_t>(ctx);
    case DT_UINT64:
      return DoCompute<uint64_t>(ctx);
    case DT_FLOAT16:
      return DoCompute<Eigen::half>(ctx);
    case DT_FLOAT:
      return DoCompute<float>(ctx);
    case DT_BOOL:
      return DoCompute<bool>(ctx);
    case DT_DOUBLE:
      return DoCompute<double>(ctx);
    case DT_COMPLEX64:
      return DoCompute<std::complex<float>>(ctx);
    case DT_COMPLEX128:
      return DoCompute<std::complex<double>>(ctx);
    default:
      KERNEL_LOG_ERROR("op kernel data type [%u] not support.", data_type);
      return KERNEL_STATUS_PARAM_INVALID;
  }
  KERNEL_LOG_DEBUG("Execute SparseSplit end.");
  return true;
}

void SparseSplitCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  node_wpt_ = kernel_node;
  auto x1_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputX1);
  auto x2_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputX2);
  MS_EXCEPTION_IF_CHECK_FAIL(x1_dtype == x2_dtype, "The type of input x1 must be the same as x2");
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
std::vector<KernelAttr> SparseSplitCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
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


MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseSplit, SparseSplitCpuKernelMod);

}  // namespace kernel
}  // namespace mindspore
