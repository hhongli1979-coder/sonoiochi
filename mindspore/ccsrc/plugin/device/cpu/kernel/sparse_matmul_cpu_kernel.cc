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

#include "plugin/device/cpu/kernel/sparse_matmul_cpu_kernel.h"
#include <algorithm>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseMatMulInputsNum = 4;
constexpr size_t kSparseMatMulOutputsNum = 1;
constexpr size_t kSparseMatMulOutputShapeSize = 2;
constexpr size_t kSparseMatMulDenseShapeSize = 2;
constexpr size_t kIndicesSizeNum = 2;
constexpr size_t kValueSize = 1;
constexpr size_t kIndices2rdDimNum = 2;
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kIndex2 = 2;
constexpr size_t kIndex3 = 3;
#define ADD_KERNEL(t1, t2, t3, t4, t5) \
  KernelAttr()                         \
    .AddInputAttr(kNumberType##t1)     \
    .AddInputAttr(kNumberType##t2)     \
    .AddInputAttr(kNumberType##t3)     \
    .AddInputAttr(kNumberType##t4)     \
    .AddOutputAttr(kNumberType##t5)
}  // namespace

bool SparseMatMulCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', got empty inputs or outputs, which is invalid.";
    return false;
  }
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  return true;
}

int SparseMatMulCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs,
                                     const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto indices_shape = inputs.at(kIndex0)->GetShapeVector();
  if (indices_shape.size() != kIndicesSizeNum && LongToSize(indices_shape[kIndex1]) != kIndices2rdDimNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'indices' must be a 2-D Tensor and the second dimension length "
                      << "must be 2, but got 'indices' shape: " << Vector2Str(indices_shape) << ".";
  }
  auto values_shape = inputs.at(kIndex1)->GetShapeVector();
  if (values_shape.size() != kValueSize || values_shape[kIndex0] != indices_shape[kIndex0]) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'values' must be a 1-D Tensor and the first dimension length "
                         "must be equal to the first dimension length of 'indices', but got 'values' shape: "
                      << Vector2Str(values_shape) << " and 'indices' shape: " << Vector2Str(indices_shape) << ".";
  }
  output_shape_ = outputs.at(kIndex0)->GetShapeVector();
  values_size_ = LongToSize(values_shape[kIndex0]);
  b_shape_ = inputs.at(kIndex3)->GetShapeVector();
  if (b_shape_.size() != kSparseMatMulDenseShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of 'dense' must be "
                      << kSparseMatMulDenseShapeSize << "-D, but got: " << b_shape_.size() << "-D.";
  }
  if (output_shape_.size() != kSparseMatMulOutputShapeSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of output must be "
                      << kSparseMatMulOutputShapeSize << "-D, but got: " << output_shape_.size() << "-D.";
  }
  return KRET_OK;
}

template <typename I, typename T>
bool SparseMatMulCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &workspace,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseMatMulInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseMatMulOutputsNum, kernel_name_);
  if (outputs[kIndex0]->size == 0) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', output memory size must be greater than 0, but got 0.";
    return false;
  }

  auto ret = memset_s(outputs[kIndex0]->addr, outputs[kIndex0]->size, 0, outputs[kIndex0]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', memset output failed. Error no: " << ret;
  }

  const auto *a_indices = static_cast<I *>(inputs[kIndex0]->addr);
  const auto *a_values = static_cast<T *>(inputs[kIndex1]->addr);
  const auto *b = static_cast<T *>(inputs[kIndex3]->addr);
  auto *out = static_cast<T *>(outputs[kIndex0]->addr);
  const size_t indices_length = inputs[kIndex0]->size / sizeof(I);
  const size_t values_length = inputs[kIndex1]->size / sizeof(T);
  const size_t b_length = inputs[kIndex3]->size / sizeof(T);
  const size_t dim_num = 2;
  const size_t out_dim_0 = output_shape_[kIndex0];
  const size_t out_dim_1 = output_shape_[kIndex1];
  const size_t b_dim_0 = b_shape_[kIndex0];
  const size_t b_dim_1 = b_shape_[kIndex1];
  const size_t same_dim = b_dim_0;
  for (size_t i = 0; i < values_size_; ++i) {
    if (i * dim_num + 1 >= indices_length) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the index of 'indices' out of bounds.";
    }
    if (i >= values_length) {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the index of 'values' out of bounds.";
    }
    const int row = static_cast<int>(a_indices[i * dim_num]);
    const int col = static_cast<int>(a_indices[i * dim_num + 1]);
    if (row >= SizeToInt(out_dim_0) || row < 0 || col >= SizeToInt(same_dim) || col < 0) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                               << "', the indices including out of bounds index, row range: [0, " << out_dim_0
                               << "), col range: [0, " << same_dim << "), but got row: " << row << ", col: " << col;
    }
    const size_t row_s = IntToSize(row);
    const size_t col_s = IntToSize(col);
    for (size_t n = 0; n < out_dim_1; ++n) {
      if (col_s * b_dim_1 + n >= b_length) {
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the index of 'b' out of bounds.";
      }
      const T b_value = b[col_s * b_dim_1 + n];
      out[row_s * out_dim_1 + n] += a_values[i] * b_value;
    }
  }
  return true;
}
const std::vector<std::pair<KernelAttr, SparseMatMulCpuKernelMod::KernelRunFunc>>
  &SparseMatMulCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, SparseMatMulCpuKernelMod::KernelRunFunc>> func_list = {
    {ADD_KERNEL(Int32, Int8, Int32, Int8, Int8), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, int8_t>},
    {ADD_KERNEL(Int64, Int8, Int64, Int8, Int8), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, int8_t>},
    {ADD_KERNEL(Int32, Int16, Int32, Int16, Int16), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, int16_t>},
    {ADD_KERNEL(Int64, Int16, Int64, Int16, Int16), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, int16_t>},
    {ADD_KERNEL(Int32, Int32, Int32, Int32, Int32), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, int32_t>},
    {ADD_KERNEL(Int64, Int32, Int64, Int32, Int32), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, int32_t>},
    {ADD_KERNEL(Int32, Int64, Int32, Int64, Int64), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, int64_t>},
    {ADD_KERNEL(Int64, Int64, Int64, Int64, Int64), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, int64_t>},
    {ADD_KERNEL(Int32, UInt8, Int32, UInt8, UInt8), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, uint8_t>},
    {ADD_KERNEL(Int64, UInt8, Int64, UInt8, UInt8), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, uint8_t>},
    {ADD_KERNEL(Int32, UInt16, Int32, UInt16, UInt16), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, uint16_t>},
    {ADD_KERNEL(Int64, UInt16, Int64, UInt16, UInt16), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, uint16_t>},
    {ADD_KERNEL(Int32, UInt32, Int32, UInt32, UInt32), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, uint32_t>},
    {ADD_KERNEL(Int64, UInt32, Int64, UInt32, UInt32), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, uint32_t>},
    {ADD_KERNEL(Int32, UInt64, Int32, UInt64, UInt64), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, uint64_t>},
    {ADD_KERNEL(Int64, UInt64, Int64, UInt64, UInt64), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, uint64_t>},
    {ADD_KERNEL(Int32, Float64, Int32, Float64, Float64), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, double>},
    {ADD_KERNEL(Int64, Float64, Int64, Float64, Float64), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, double>},
    {ADD_KERNEL(Int32, Float32, Int32, Float32, Float32), &SparseMatMulCpuKernelMod::LaunchKernel<int32_t, float>},
    {ADD_KERNEL(Int64, Float32, Int64, Float32, Float32), &SparseMatMulCpuKernelMod::LaunchKernel<int64_t, float>},
  };
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseMatMul, SparseMatMulCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
