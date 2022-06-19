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

#include <thread>
#include <vector>
#include <algorithm>
#include <map>
#include<string>
#include<math.h>
#include "plugin/device/cpu/kernel/sparse_matrix_softmax_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputsNum = 5;
constexpr size_t kOutputsNum = 5;
constexpr size_t logits_dense_shape = 0;
constexpr size_t logits_batch_pointers = 1;
constexpr size_t logits_row_pointers = 2;
constexpr size_t logits_col_indices = 3;
constexpr size_t logits_values = 4;
constexpr char kKernelName[] = "sparse_matrix_softmax";
}    //namespace
bool SparseMatrixSoftmaxCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs){
  kernel_name_ = base_operator->name();
  dtype_ = inputs[4]->GetDtype();

  return true;
}
int SparseMatrixSoftmaxCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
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

auto *input_logits_dense_shape = reinterpret_cast<float *>(inputs[logits_batch_pointers]->addr);
auto *input_logits_batch_pointers = reinterpret_cast<float *>(inputs[logits_batch_pointers]->addr);
auto *input_logits_row_pointers = reinterpret_cast<float *>(inputs[logits_row_pointers]->addr);
auto *input_logits_col_indices = reinterpret_cast<float *>(inputs[logits_col_indices]->addr);
auto *input_logits_values = reinterpret_cast<float *>(inputs[logits_values]->addr);

auto *output_logits_dense_shape = reinterpret_cast<float *>(outputs[logits_batch_pointers]->addr);
auto *output_logits_batch_pointers = reinterpret_cast<float *>(outputs[logits_batch_pointers]->addr);
auto *output_logits_row_pointers = reinterpret_cast<float *>(outputs[logits_row_pointers]->addr);
auto *output_logits_col_indices = reinterpret_cast<float *>(outputs[logits_col_indices]->addr);
auto *output_logits_values = reinterpret_cast<float *>(outputs[logits_values]->addr);

 auto ret = memcpy_s(output_logits_dense_shape, outputs[logits_dense_shape]->size, input_logits_dense_shape, inputs[logits_dense_shape]->size);
   if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
 ret = memcpy_s(output_logits_batch_pointers, outputs[logits_batch_pointers]->size, input_logits_batch_pointers, inputs[logits_batch_pointers]->size);
   if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
 ret = memcpy_s(output_logits_row_pointers , outputs[logits_row_pointers]->size, input_logits_row_pointers , inputs[logits_row_pointers]->size);
   if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
 ret = memcpy_s(output_logits_col_indices , outputs[logits_col_indices ]->size, input_logits_col_indices , inputs[logits_col_indices]->size);
   if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
 *output_logits_dense_shape= *input_logits_dense_shape;
 *output_logits_batch_pointers = *input_logits_batch_pointers;
 *output_logits_row_pointers = *input_logits_row_pointers;
 *output_logits_col_indices = *input_logits_col_indices;
 size_t length = inputs[logits_values]->size / input_logits_values[0];
  if (dtype_ == kNumberTypeFloat16 || dtype_ == kNumberTypeFloat32) {
    LaunchKernel(input_logits_values, output_logits_values,length);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of 'logits_values' must be Float16 or Float32, but got "
                      << TypeIdToType(dtype_)->ToString();
  }
  return true;
}


template <typename T>

void SparseMatrixSoftmaxCpuKernelMod:: LaunchKernel(T *input_logits_values,T *output_logits_values,size_t length){
size_t total=0;
size_t MAX=input_logits_values[0];

for (size_t i =1;i <length;i++){
    if(MAX < input_logits_values[i]){
     MAX=input_logits_values[i];
    }
}
for (size_t i =0;i <length;i++){
    total+=exp(input_logits_values[i]-MAX);
}
for (size_t i =0;i <length;i++){
    output_logits_values[i]=exp(input_logits_values[i]-MAX)/total;
}
}

std::vector<KernelAttr> SparseMatrixSoftmaxCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseMatrixSoftmax, SparseMatrixSoftmaxCpuKernelMod);
}    //kernel
}    //mindspore