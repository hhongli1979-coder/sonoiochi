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
#include <algorithm>
#include <complex>

#include "plugin/device/cpu/kernel/sparse_slice_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/eigen/eigen_common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
constexpr int64_t kSparseSliceInputsNum = 5;
constexpr int64_t kSparseSliceOutputsNum = 3;

#define ADD_KERNEL(dtype, type)                    \
  {                                                \
    KernelAttr()                                   \
      .AddInputAttr(kNumberTypeInt64)              \
      .AddInputAttr(kNumberType##dtype)            \
      .AddInputAttr(kNumberTypeInt64)              \
      .AddInputAttr(kNumberTypeInt64)              \
      .AddInputAttr(kNumberTypeInt64)              \
      .AddOutputAttr(kNumberTypeInt64)             \
      .AddOutputAttr(kNumberType##dtype)           \
      .AddOutputAttr(kNumberTypeInt64),            \
      &SparseSliceCpuKernelMod::LaunchKernel<type> \
  }
}  // namespace

bool SparseSliceCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  MS_ERROR_IF_NULL_W_RET_VAL(base_operator, false);
  if (!MatchKernelFunc(base_operator, inputs, outputs)) {
    return false;
  }
  kernel_name_ = base_operator->name();
  is_need_retrieve_output_shape_ = true;
  return true;
}

int SparseSliceCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret == KRET_UNKNOWN_OUT_SHAPE) {
    outputs_ = outputs;
    const auto input_indices_shape= inputs[kIndex0]->GetShapeVector();

    // TODO: check shape

    nnz_ = input_indices_shape[0];
    rank_ = input_indices_shape[1];

    output_size_list_.clear();
    (void)output_size_list_.emplace_back(nnz_ * rank_ * GetTypeByte(TypeIdToType(inputs[0]->GetDtype())));
    (void)output_size_list_.emplace_back(nnz_ * GetTypeByte(TypeIdToType(inputs[1]->GetDtype())));
    (void)output_size_list_.emplace_back(rank_ * GetTypeByte(TypeIdToType(inputs[2]->GetDtype())));
  }
  return ret;
}

void SparseSliceCpuKernelMod::SyncData() {
  outputs_[0]->SetShapeVector(ShapeVector({slice_nnz_, rank_}));
  outputs_[1]->SetShapeVector(ShapeVector({slice_nnz_}));
  outputs_[2]->SetShapeVector(ShapeVector({rank_}));
}

template <typename T>
bool SparseSliceCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &workspace,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseSliceInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseSliceOutputsNum, kernel_name_);
  auto input_indices = static_cast<int64_t *>(inputs[kIndex0]->addr);
  auto input_values = static_cast<T *>(inputs[kIndex1]->addr);
  auto input_shape = static_cast<int64_t *>(inputs[kIndex2]->addr);
  auto input_start = static_cast<int64_t *>(inputs[kIndex3]->addr);
  auto input_size = static_cast<int64_t *>(inputs[kIndex4]->addr);
  auto output_indices = static_cast<int64_t *>(outputs[kIndex0]->addr);
  auto output_values = static_cast<T *>(outputs[kIndex1]->addr);
  auto output_shape = static_cast<int64_t *>(outputs[kIndex2]->addr);

  SliceCompute<T>(input_indices, input_values, input_shape, input_start, input_size, output_indices, output_values,
           output_shape);

  return true;
}

template <typename T>
void SparseSliceCpuKernelMod::SliceCompute(int64_t *input_indices, T *input_values, int64_t *input_shape,
                                    int64_t *start, int64_t *size, int64_t *output_indices,
                                    T *output_values, int64_t *output_shape) {
  for (size_t dim = 0; dim < LongToSize(rank_); dim++) {
    const auto input_size = input_shape[dim];
    const auto start_index = start[dim];
    const auto slice_size = size[dim];

    if (start_index + slice_size < input_size) {
      output_shape[dim] = slice_size;
    } else if (start_index < input_size) {
      output_shape[dim] = input_size - start_index;
    } else {
      output_shape[dim] = 0;
    }
  }

  ShapeVector indices_shape = ShapeVector({nnz_, rank_});
  ShapeVector values_shape = ShapeVector({nnz_});
  const auto input_indices_t = (EigenTensor(indices_shape, input_indices)).matrix<int64_t>();
  const auto input_values_t = (EigenTensor(values_shape, input_values)).vec<T>();
  auto output_indices_t = (EigenTensor(indices_shape, output_indices)).matrix<int64_t>();
  auto output_values_t = (EigenTensor(values_shape, output_values)).vec<T>();

  // TODO: check value

  int64_t count = 0;
  for (size_t i = 0; i < LongToSize(nnz_); i++) {
    bool hit = true;
    for (size_t dim = 0; dim < LongToSize(rank_); dim++) {
      if (!(start[dim] <= input_indices_t(i, dim) && input_indices_t(i, dim) < start[dim] + size[dim])) {
        hit = false;
        break;
      }
    }
    if (!hit) {
      continue;
    }
    output_values_t(count) = static_cast<T>(input_values_t(i));
    for (size_t dim = 0; dim < LongToSize(rank_); dim++) {
      output_indices_t(count, dim) = input_indices_t(i, dim) - start[dim];
    }
    count++;
  }
  slice_nnz_ = count;
}

const std::vector<std::pair<KernelAttr, SparseSliceCpuKernelMod::KernelRunFunc>> &SparseSliceCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, SparseSliceCpuKernelMod::KernelRunFunc>> func_list = {
    ADD_KERNEL(Bool, bool),
    ADD_KERNEL(UInt8, uint8_t),
    ADD_KERNEL(UInt16, uint16_t),
    ADD_KERNEL(Int8, int8_t),
    ADD_KERNEL(Int16, int16_t),
    ADD_KERNEL(Int32, int),
    ADD_KERNEL(Int64, int64_t),
    ADD_KERNEL(Float16, float16),
    ADD_KERNEL(Float32, float),
    ADD_KERNEL(Float64, double),
    ADD_KERNEL(Complex64, complex64),
    ADD_KERNEL(Complex128, complex128),
  };
  return func_list;
}  // namespace kernel
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseSlice, SparseSliceCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
