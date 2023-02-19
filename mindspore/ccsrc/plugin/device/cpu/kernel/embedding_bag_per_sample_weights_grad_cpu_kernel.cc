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
#include "plugin/device/cpu/kernel/embedding_bag_per_sample_weights_grad_cpu_kernel.h"

#include <iostream>
#include <string>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kEmbeddingBagPerSampleWeightsGradInputsNum = 5;
constexpr size_t kEmbeddingBagPerSampleWeightsGradOutputsNum = 1;
constexpr size_t k_1D_shape = 1;
constexpr size_t k_2D_shape = 2;
const std::string kmode = "mode";
const std::string ksum = "sum";
}  // namespace

bool EmbeddingBagPerSampleWeightsGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                       const std::vector<KernelTensorPtr> &inputs,
                                                       const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmbeddingBagPerSampleWeightsGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmbeddingBagPerSampleWeightsGradOutputsNum, kernel_name_);

  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);

  if (prim->HasAttr(kmode)) {
    mode = GetValue<std::string>(prim->GetAttr(kmode));
  }
  if (mode != ksum) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', it only support mode:sum.";
  }

  return MatchKernelFunc(base_operator, inputs, outputs);
}

int EmbeddingBagPerSampleWeightsGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                        const std::vector<KernelTensorPtr> &inputs,
                                                        const std::vector<KernelTensorPtr> &outputs,
                                                        const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }

  grad_shape = inputs[kIndex0]->GetDeviceShapeAdaptively();
  indices_shape = inputs[kIndex1]->GetDeviceShapeAdaptively();
  offset_shape = inputs[kIndex2]->GetDeviceShapeAdaptively();
  offset2bag_shape = inputs[kIndex3]->GetDeviceShapeAdaptively();
  weight_shape = inputs[kIndex4]->GetDeviceShapeAdaptively();

  output_shape = outputs[kIndex0]->GetDeviceShapeAdaptively();

  if (grad_shape.size() != k_2D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the input grad should be 2D tensor.";
  }
  if (indices_shape.size() != k_1D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the input indices should be 1D tensor.";
  }
  if (offset_shape.size() != k_1D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the input offset should be 1D tensor.";
  }
  if (offset2bag_shape.size() != k_1D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the input offset2bag should be 1D tensor.";
  }
  if (weight_shape.size() != k_2D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the input weight should be 2D tensor.";
  }
  if (output_shape.size() != k_1D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the output should be 1D tensor.";
  }

  if (grad_shape[kIndex1] != weight_shape[kIndex1]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the grad_shape[1] should be same with weight_shape[1].";
  }
  if (grad_shape[kIndex0] != offset_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the grad_shape[0] should be same with offset_shape[0].";
  }
  if (indices_shape[kIndex0] != offset2bag_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the indices_shape[0] should be same with offset2bag_shape[0].";
  }
  if (output_shape[kIndex0] != indices_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the output_shape[0] should be same with indices_shape[0].";
  }
  grad_dtype = inputs[kIndex0]->GetDtype();
  indices_type = inputs[kIndex1]->GetDtype();
  offset_type = inputs[kIndex2]->GetDtype();
  offset2bag_type = inputs[kIndex3]->GetDtype();
  weight_type = inputs[kIndex4]->GetDtype();
  output_type = outputs[kIndex0]->GetDtype();
  if (grad_dtype != output_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input_0 dtype should be same with output.";
  }
  if (grad_dtype != weight_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input_0 dtype should be same with weight.";
  }
  if (indices_type != offset_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices dtype should be same with offset.";
  }

  return KRET_OK;
}

template <typename scalar_t, typename index_t>
bool EmbeddingBagPerSampleWeightsGradCpuKernelMod::EmbeddingBagPerSampleWeightsGradCompute(
  const std::vector<kernel::AddressPtr> &inputs,
  const std::vector<kernel::AddressPtr> &outputs) {
  int64_t embedding_features = grad_shape[kIndex1];
  int64_t num_sample = indices_shape[kIndex0];
  int64_t offset_num = offset_shape[kIndex0];
  int64_t num_embeddings = weight_shape[kIndex0];

  auto grad_data = reinterpret_cast<scalar_t *>(inputs[kIndex0]->addr);
  auto weight_data = reinterpret_cast<scalar_t *>(inputs[kIndex4]->addr);
  auto indices_data = reinterpret_cast<index_t *>(inputs[kIndex1]->addr);
  
  auto output_data = reinterpret_cast<scalar_t *>(outputs[kIndex0]->addr);

  memset_s(output_data, sizeof(scalar_t) * num_sample, 0, sizeof(scalar_t) * num_sample);
  
  std::vector<index_t> offset2bag_data(num_sample, 0);
  auto offset_data = reinterpret_cast<index_t *>(inputs[kIndex2]->addr);
  
  if (offset_data[kIndex0] != 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the first element of offsets should be 0.";
  }
  for (int i = 0; i < num_sample; i++) {
    if (indices_data[i] < 0 || indices_data[i]>=num_embeddings) {
      MS_EXCEPTION(ValueError)
        << "For 'EmbeddingBagPerSampleWeightsGrad', the element of indices should be in range [0, num_embeddings).";
    }
  }
  
  for (int i=0;i<offset_num;i++) {
    if (offset_data[i] < 0 || offset_data[i]>=num_sample) {
      MS_EXCEPTION(ValueError)
        << "For 'EmbeddingBagPerSampleWeightsGrad', the element of offsets should be in range [0, indices_lens).";
    }
  }
  
  if (offset2bag_shape.size() == 0) {
    for (int i = 0; i < offset_num; i++) {
      if (num_sample > offset_data[i]) {
        offset2bag_data[offset_data[i]] += 1;
      }
    }
    offset2bag_data[0] -= 1;
    for (int i = 0; i < num_sample; i++) {
      if (i != 0) {
        offset2bag_data[i] += offset2bag_data[i - 1];
      }
    }
  } else {
    auto *offset2bag_data_ = reinterpret_cast<index_t *>(inputs[kIndex3]->addr);
    int64_t offset2bag_size = offset2bag_shape[kIndex0];
    for (int i = 0; i < offset2bag_size; i++) {
      offset2bag_data[i] = offset2bag_data_[i];
    }
  }
  
  for (int sample_idx = 0; sample_idx < num_sample; sample_idx++) {
    auto grad_ptr = grad_data + embedding_features * offset2bag_data[sample_idx];
    auto weight_ptr = weight_data + embedding_features * indices_data[sample_idx];
    for (int j = 0; j < embedding_features; j++) {
      output_data[sample_idx] += grad_ptr[j] * weight_ptr[j];
    }
  }
  
  // auto shard_outer = [&](int64_t start, int64_t end) {
  //   for (int sample_idx = start; sample_idx < end; sample_idx++) {
  //     auto grad_ptr = grad_data + embedding_features * offset2bag_data[sample_idx];
  //     auto weight_ptr = weight_data + embedding_features * indices_data[sample_idx];
  //     for (int j = 0; j < embedding_features; j++) {
  //       output_data[sample_idx] += grad_ptr[j] * weight_ptr[j];
  //     }
  //   }
  // };
  // ParallelLaunchAutoSearch(shard_outer, num_sample, this, &parallel_search_info_);
  
  return true;
}

template <typename scalar_t>
bool EmbeddingBagPerSampleWeightsGradCpuKernelMod::EmbeddingBagPerSampleWeightsGrad_COMPUTE_CASE(
  const std::vector<kernel::AddressPtr> &inputs,
  const std::vector<kernel::AddressPtr> &outputs) {
  switch (indices_type) {
    case kNumberTypeInt32:
      return EmbeddingBagPerSampleWeightsGradCompute<scalar_t, int32_t>(inputs, outputs);
    case kNumberTypeInt64:
      return EmbeddingBagPerSampleWeightsGradCompute<scalar_t, int64_t>(inputs, outputs);
    default:
      MS_EXCEPTION(ValueError)
        << "For 'EmbeddingBagPerSampleWeightsGrad', indices_type must be in [int32, int64].";
      return false;
  }
}

template <typename T>
bool EmbeddingBagPerSampleWeightsGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                               const std::vector<kernel::AddressPtr> &workspace,
                                                               const std::vector<kernel::AddressPtr> &outputs) {
  bool res = false;
  if (grad_dtype == kNumberTypeFloat32) {
    res = EmbeddingBagPerSampleWeightsGrad_COMPUTE_CASE<T>(inputs, outputs);
  } else if (grad_dtype == kNumberTypeFloat16) {
    res = EmbeddingBagPerSampleWeightsGrad_COMPUTE_CASE<T>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError)
      << "For 'EmbeddingBagPerSampleWeightsGrad', the dtype of input grad should be float16 or float32.";
  }
  return res;
}

const std::vector<std::pair<KernelAttr, EmbeddingBagPerSampleWeightsGradCpuKernelMod::KernelRunFunc>> &EmbeddingBagPerSampleWeightsGradCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, EmbeddingBagPerSampleWeightsGradCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
         .AddInputAttr(kNumberTypeFloat32)
         .AddInputAttr(kNumberTypeInt64)
         .AddInputAttr(kNumberTypeInt64)
         .AddInputAttr(kNumberTypeInt64)
         .AddInputAttr(kNumberTypeFloat32)
         .AddOutputAttr(kNumberTypeFloat32),
       &EmbeddingBagPerSampleWeightsGradCpuKernelMod::LaunchKernel<float>},
      {KernelAttr()
         .AddInputAttr(kNumberTypeFloat32)
         .AddInputAttr(kNumberTypeInt32)
         .AddInputAttr(kNumberTypeInt32)
         .AddInputAttr(kNumberTypeInt32)
         .AddInputAttr(kNumberTypeFloat32)
         .AddOutputAttr(kNumberTypeFloat32),
       &EmbeddingBagPerSampleWeightsGradCpuKernelMod::LaunchKernel<float>},
      {KernelAttr()
         .AddInputAttr(kNumberTypeFloat16)
         .AddInputAttr(kNumberTypeInt64)
         .AddInputAttr(kNumberTypeInt64)
         .AddInputAttr(kNumberTypeInt64)
         .AddInputAttr(kNumberTypeFloat16)
         .AddOutputAttr(kNumberTypeFloat16),
       &EmbeddingBagPerSampleWeightsGradCpuKernelMod::LaunchKernel<float16>},
      {KernelAttr()
         .AddInputAttr(kNumberTypeFloat16)
         .AddInputAttr(kNumberTypeInt32)
         .AddInputAttr(kNumberTypeInt32)
         .AddInputAttr(kNumberTypeInt32)
         .AddInputAttr(kNumberTypeFloat16)
         .AddOutputAttr(kNumberTypeFloat16),
       &EmbeddingBagPerSampleWeightsGradCpuKernelMod::LaunchKernel<float16>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EmbeddingBagPerSampleWeightsGrad, EmbeddingBagPerSampleWeightsGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
