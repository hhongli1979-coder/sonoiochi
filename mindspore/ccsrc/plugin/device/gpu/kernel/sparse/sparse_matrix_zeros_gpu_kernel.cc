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
#include <functional>
#include <algorithm>
#include "plugin/device/gpu/kernel/sparse/sparse_matrix_zeros_gpu_kernel.h"
namespace mindspore {
namespace kernel {
bool SparseMatrixZerosGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                         const std::vector<KernelTensorPtr> &inputs,
                                         const std::vector<KernelTensorPtr> &outputs) {
  constexpr size_t kSparseMatrixZerosInputsNum = 1;
  constexpr size_t kSparseMatrixZerosOutputsNum = 1;
  kernel_name_ = base_operator->GetPrim()->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseMatrixZerosInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseMatrixZerosOutputsNum, kernel_name_);

  return true;
}

int SparseMatrixZerosGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                          const std::vector<KernelTensorPtr> &inputs,
                                          const std::vector<KernelTensorPtr> &outputs,
                                          const std::map<uint32_t, tensor::TensorPtr> &others) {
  int ret = KRET_OK;
  if ((ret = KernelMod::Resize(base_operator, inputs, outputs)) != 0) {
    MS_LOG(ERROR) << kernel_name_ << " reinit failed.";
    return ret;
  }

  input_dense_shape_ = std::vector<size_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
                                           inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  dense_shape_elements_ =
    std::accumulate(input_dense_shape_.begin(), input_dense_shape_.end(), 1, std::multiplies<size_t>());
  return KRET_OK;
}

bool SparseMatrixZerosGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                 const std::vector<AddressPtr> &workspace,
                                                 const std::vector<AddressPtr> &outputs) {
  auto cuda_stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  MS_EXCEPTION_IF_NULL(cuda_stream);
  int *x_dense_shape = GetDeviceAddress<int>(inputs, kIndex0);

  int *y_dense_shape = GetDeviceAddress<int>(outputs, kIndex0);

  bool is_nullptr = (x_dense_shape == nullptr) || (y_dense_shape == nullptr);
  if (is_nullptr) {
    MS_LOG(ERROR) << " NULL pointers. ";
    return false;
  }
  return true;
}

std::vector<std::pair<KernelAttr, SparseMatrixZerosGpuKernelMod::SparseMatrixZerosLaunchFunc>>
  SparseMatrixZerosGpuKernelMod::func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32).AddOutInRef(0, 0),
     &SparseMatrixZerosGpuKernelMod::LaunchKernel},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64).AddOutInRef(0, 0),
     &SparseMatrixZerosGpuKernelMod::LaunchKernel},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutInRef(0, 0),
     &SparseMatrixZerosGpuKernelMod::LaunchKernel},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNu64mberTypeFloat64).AddOutInRef(0, 0),
     &SparseMatrixZerosGpuKernelMod::LaunchKernel},
};

std::vector<KernelAttr> SparseMatrixZerosGpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseMatrixZerosLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseMatrixZeros, SparseMatrixZerosGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
