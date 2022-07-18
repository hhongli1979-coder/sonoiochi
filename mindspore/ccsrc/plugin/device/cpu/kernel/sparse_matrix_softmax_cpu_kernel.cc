/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/sparse_matrix_softmax_cpu_kernel.h"

#include <cmath>
#include <thread>
#include <vector>
#include <algorithm>
#include <map>
#include <string>
#include <functional>

#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputNum = 5;
constexpr size_t kOutputNum = 5;
constexpr size_t logits_dense_shape = 0;
constexpr size_t logits_batch_pointers = 1;
constexpr size_t logits_col_indices = 2;
constexpr size_t logits_row_pointers = 3;
constexpr size_t logits_values = 4;
constexpr char kKernelName[] = "sparse_matrix_softmax";
}  // namespace
bool SparseMatrixSoftmaxCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                           const std::vector<KernelTensorPtr> &inputs,
                                           const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  dtype_ = inputs[logits_values]->GetDtype();
  size_t input_num = inputs.size();
  if (input_num != kInputNum) {
    MS_LOG(ERROR) << "For " << kernel_name_
                  << ", input should be x_dense_shape, x_batch_pointers, x_row_pointers, x_col_indices, x_values "
                  << kInputNum << " tensors, but get " << input_num;
    return false;
  }
  return true;
}
int SparseMatrixSoftmaxCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                            const std::vector<KernelTensorPtr> &inputs,
                                            const std::vector<KernelTensorPtr> &outputs,
                                            const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != 0) {
    return ret;
  }
  return 0;
}

bool SparseMatrixSoftmaxCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                             const std::vector<AddressPtr> &outputs) {
  auto *input_logits_dense_shape = reinterpret_cast<int *>(inputs[logits_dense_shape]->addr);
  auto *input_logits_batch_pointers = reinterpret_cast<int *>(inputs[logits_batch_pointers]->addr);
  auto *input_logits_row_pointers = reinterpret_cast<int *>(inputs[logits_row_pointers]->addr);
  auto *input_logits_col_indices = reinterpret_cast<int *>(inputs[logits_col_indices]->addr);
  auto *input_logits_values = reinterpret_cast<float *>(inputs[logits_values]->addr);

  auto *output_logits_dense_shape = reinterpret_cast<int *>(outputs[logits_dense_shape]->addr);
  auto *output_logits_batch_pointers = reinterpret_cast<int *>(outputs[logits_batch_pointers]->addr);
  auto *output_logits_row_pointers = reinterpret_cast<int *>(outputs[logits_row_pointers]->addr);
  auto *output_logits_col_indices = reinterpret_cast<int *>(outputs[logits_col_indices]->addr);
  auto *output_logits_values = reinterpret_cast<float *>(outputs[logits_values]->addr);

  auto ret = memcpy_s(output_logits_dense_shape, outputs[logits_dense_shape]->size, input_logits_dense_shape,
                      inputs[logits_dense_shape]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
  ret = memcpy_s(output_logits_batch_pointers, outputs[logits_batch_pointers]->size, input_logits_batch_pointers,
                 inputs[logits_batch_pointers]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
  ret = memcpy_s(output_logits_row_pointers, outputs[logits_row_pointers]->size, input_logits_row_pointers,
                 inputs[logits_row_pointers]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
  ret = memcpy_s(output_logits_col_indices, outputs[logits_col_indices]->size, input_logits_col_indices,
                 inputs[logits_col_indices]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }

  if (dtype_ == kNumberTypeFloat16 || dtype_ == kNumberTypeFloat32) {
    LaunchKernel(input_logits_values, output_logits_values, input_logits_col_indices, input_logits_dense_shape);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dtype of 'logits_values' must be Float16 or Float32, but got "
                      << TypeIdToType(dtype_)->ToString();
  }
  return true;
}

template <typename T>

void SparseMatrixSoftmaxCpuKernelMod::LaunchKernel(T *input_logits_values, T *output_logits_values,
                                                   int *input_logits_col_indices, int *input_logits_dense_shape) {
  float total = 0;
  size_t MAX = input_logits_values[0];
  int row_index = input_logits_dense_shape[0];
  int start = 0;
  for (int i = 1; i <= row_index; i++) {
    int single_index = (input_logits_col_indices[i] - input_logits_col_indices[i - 1]);
    for (int k = 0; k < single_index; k++) {
      if (input_logits_values[k + start] > MAX) MAX = input_logits_values[k + start];
    }
    for (int k = 0; k < single_index; k++) {
      total = total + exp(input_logits_values[k + start] - MAX);
    }
    for (int k = 0; k < single_index; k++) {
      output_logits_values[k + start] = exp(input_logits_values[k + start] - MAX) / total;
    }
    start = start + single_index;
    MAX = input_logits_values[start];
    total = 0;
  }
}

std::vector<KernelAttr> SparseMatrixSoftmaxCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeFloat32),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeFloat16),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeFloat16),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeFloat32)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseMatrixSoftmax, SparseMatrixSoftmaxCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
