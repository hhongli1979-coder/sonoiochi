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

#include <cusparse_v2.h>
#include "mindspore/ccsrc/plugin/device/gpu/kernel/sparse/sparse_matrix_mat_mul_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

namespace mindspore {
namespace kernel {
template <typename T>
using Complex = mindspore::utils::Complex<T>;
bool SparseMatrixMatMulGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs) {
  constexpr size_t inputs_num = 6;
  constexpr size_t outputs_num = 1;
  kernel_name_ = base_operator->GetPrim()->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), inputs_num, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), outputs_num, kernel_name_);
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << kernel_name_ << " does not support this kernel data type: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;

  // config input size
  auto x1_values_shape_vector = inputs[kIndex4]->GetShapeVector();
  auto x2_shape_vector = inputs[kIndex5]->GetShapeVector();
  _x1_nonzero_num = size_t(x1_values_shape_vector[0]);
  _x2_num_rows = size_t(x2_shape_vector[0]);
  _x2_num_cols = size_t(x2_shape_vector[1]);

  return true;
}

int SparseMatrixMatMulGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                           const std::vector<KernelTensorPtr> &inputs,
                                           const std::vector<KernelTensorPtr> &outputs,
                                           const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost); ret != KRET_OK) {
    return ret;
  }

  return KRET_OK;
}

template <typename DataType, typename IndexType>
bool SparseMatrixMatMulGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                  const std::vector<AddressPtr> &workspace,
                                                  const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  MS_EXCEPTION_IF_NULL(cuda_stream);
  IndexType *x1_dense_shape = GetDeviceAddress<IndexType>(inputs, kIndex0);
  IndexType *x1_batch_pointers = GetDeviceAddress<IndexType>(inputs, kIndex1);
  IndexType *x1_row_pointers = GetDeviceAddress<IndexType>(inputs, kIndex2);
  IndexType *x1_col_indices = GetDeviceAddress<IndexType>(inputs, kIndex3);
  DataType *x1_values = GetDeviceAddress<DataType>(inputs, kIndex4);
  DataType *x2_dense = GetDeviceAddress<DataType>(inputs, kIndex5);
  DataType *y_dense = GetDeviceAddress<DataType>(outputs, kIndex0);

  bool is_nullptr = (x1_dense_shape == nullptr) || (x1_batch_pointers == nullptr) || (x1_row_pointers == nullptr) ||
                    (x1_col_indices == nullptr) || (x1_values == nullptr) || (x2_dense == nullptr) ||
                    (y_dense == nullptr);
  if (is_nullptr) {
    return false;
  }

  SparseMatrixMatMul(x1_dense_shape, x1_batch_pointers, x1_row_pointers, x1_col_indices, x1_values, x2_dense, y_dense,
                     _x1_nonzero_num, _x2_num_rows, _x2_num_cols, device_id_, cuda_stream);

  return true;
}

std::vector<std::pair<KernelAttr, SparseMatrixMatMulGpuKernelMod::SparseMatrixMatMulLaunchFunc>>
  SparseMatrixMatMulGpuKernelMod::func_list_ = {
    {{KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeFloat32)
        .AddInputAttr(kNumberTypeFloat32)
        .AddOutputAttr(kNumberTypeFloat32),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<float, int32_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeFloat64)
        .AddInputAttr(kNumberTypeFloat64)
        .AddOutputAttr(kNumberTypeFloat64),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<double, int32_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeComplex64)
        .AddInputAttr(kNumberTypeComplex64)
        .AddOutputAttr(kNumberTypeComplex64),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<Complex<float>, int32_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeInt32)
        .AddInputAttr(kNumberTypeComplex128)
        .AddInputAttr(kNumberTypeComplex128)
        .AddOutputAttr(kNumberTypeComplex128),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<Complex<double>, int32_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeFloat32)
        .AddInputAttr(kNumberTypeFloat32)
        .AddOutputAttr(kNumberTypeFloat32),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<float, int64_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeFloat64)
        .AddInputAttr(kNumberTypeFloat64)
        .AddOutputAttr(kNumberTypeFloat64),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<double, int64_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeComplex64)
        .AddInputAttr(kNumberTypeComplex64)
        .AddOutputAttr(kNumberTypeComplex64),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<Complex<float>, int64_t>},
     {KernelAttr()
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeInt64)
        .AddInputAttr(kNumberTypeComplex128)
        .AddInputAttr(kNumberTypeComplex128)
        .AddOutputAttr(kNumberTypeComplex128),
      &SparseMatrixMatMulGpuKernelMod::LaunchKernel<Complex<double>, int64_t>}}};

std::vector<KernelAttr> SparseMatrixMatMulGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, SparseMatrixMatMulGpuKernelMod::SparseMatrixMatMulLaunchFunc> &pair) {
      return pair.first;
    });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseMatrixMatMul, SparseMatrixMatMulGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
