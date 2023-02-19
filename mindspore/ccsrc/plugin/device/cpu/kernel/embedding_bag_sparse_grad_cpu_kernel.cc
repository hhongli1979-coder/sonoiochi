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
#include "plugin/device/cpu/kernel/embedding_bag_sparse_grad_cpu_kernel.h"

#include <iostream>
#include <string>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kEmbeddingBagSparseGradInputsNum = 6;
constexpr size_t kEmbeddingBagSparseGradOutputsNum = 1;
constexpr size_t k_1D_shape = 1;
constexpr size_t k_2D_shape = 2;
const std::string kmode = "mode";
const std::string kscale_grad_by_freq = "scale_grad_by_freq";
const std::string knum_weights = "num_weights";
const std::string kmean = "mean";
const std::string ksum = "sum";
const std::string kmax = "max";
}  // namespace

bool EmbeddingBagSparseGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmbeddingBagSparseGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmbeddingBagSparseGradOutputsNum, kernel_name_);

  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);
  if (prim->HasAttr(kmode)) {
    mode = GetValue<std::string>(prim->GetAttr(kmode));
  }
  if (prim->HasAttr(knum_weights)) {
    num_weights = GetValue<int64_t>(prim->GetAttr(knum_weights));
  }
  if (prim->HasAttr(kscale_grad_by_freq)) {
    scale_grad_by_freq = GetValue<bool>(prim->GetAttr(kscale_grad_by_freq));
  }
  return MatchKernelFunc(base_operator, inputs, outputs);
}

int EmbeddingBagSparseGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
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
  psw_shape = inputs[kIndex4]->GetDeviceShapeAdaptively();
  bag_size_shape = inputs[kIndex5]->GetDeviceShapeAdaptively();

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

  if (output_shape.size() != k_2D_shape) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the output should be 2D tensor.";
  }

  if (grad_shape[kIndex0] != offset_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the grad_shape[0] should be same with offset_shape[0].";
  }

  if (indices_shape[kIndex0] != offset2bag_shape[kIndex0]) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the indices_shape[0] should be same with offset2bag_shape[0].";
  }
  if (mode.compare(ksum) == 0) {
    if (psw_shape != indices_shape) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', when mode is \"sum\", the input per_sample_weights's shape should be the same with indices.";
    }
  }
  grad_type = inputs[kIndex0]->GetDtype();
  indices_type = inputs[kIndex1]->GetDtype();
  offset_type = inputs[kIndex2]->GetDtype();
  offset2bag_type = inputs[kIndex3]->GetDtype();
  psw_type = inputs[kIndex4]->GetDtype();
  bag_size_type = inputs[kIndex5]->GetDtype();
  output_type = outputs[kIndex0]->GetDtype();
  if (grad_type != output_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', input_0 dtype should be same with output.";
  }
  if (indices_type != offset_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices dtype should be same with offset.";
  }
  if (indices_type != bag_size_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices dtype should be same with bag_size.";
  }
  return KRET_OK;
}

template <typename T_IN, typename T_IDX>
void EmbeddingBagSparseGradCpuKernelMod::index_select0(T_IN *input, const std::vector<T_IDX> &indices,
                                             std::vector<std::vector<T_IN>> &output, size_t len_row, size_t len_idx) {
  for (size_t i = 0; i < len_idx; i++) {
    auto cur_input_ptr = input + len_row * indices[i];
    std::vector<T_IN> cur_row(cur_input_ptr, cur_input_ptr + len_row);
    output.push_back(cur_row);
  }
}

template <typename T>
void EmbeddingBagSparseGradCpuKernelMod::mul_vec_by_scalar(std::vector<T> &v, T k) {
  transform(v.begin(), v.end(), v.begin(), [k](T &c) { return c * k; });
}

template <typename scalar_t, typename index_t>
bool EmbeddingBagSparseGradCpuKernelMod::EmbeddingBagSparseGradCompute(const std::vector<AddressPtr> &inputs,
                                                                    const std::vector<AddressPtr> &outputs) {
  auto *grad_data = reinterpret_cast<scalar_t *>(inputs[kIndex0]->addr);
  auto *indices_data = reinterpret_cast<index_t *>(inputs[kIndex1]->addr);
  auto *bag_size_data = reinterpret_cast<index_t *>(inputs[kIndex5]->addr);
  auto *output_data = reinterpret_cast<scalar_t *>(outputs[kIndex0]->addr);

  int64_t indices_shape0 = indices_shape[kIndex0];
  int64_t num_features = grad_shape[kIndex1];
  int64_t grad_shape0 = grad_shape[kIndex0];
  memset_s(output_data, sizeof(scalar_t) * num_features * num_weights, 0,
           sizeof(scalar_t) * num_features * num_weights);

  for (int i = 0; i < indices_shape0; i++) {
    if (indices_data[i] < 0 || indices_data[i] >= num_weights) {
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagSparseGrad', the element in indices should be in [0, num_embeddings).";
    }
  }
  if (scale_grad_by_freq) {
    MS_EXCEPTION(TypeError) << "For 'EmbeddingBagSparseGrad', scale_grad_by_freq not supported with sparse gradients.";
  }
  std::vector<index_t> offset2bag_data(indices_shape0, 0);
  auto *offset_data = reinterpret_cast<index_t *>(inputs[kIndex2]->addr);

  auto offset_num = offset_shape[kIndex0];
  if (offset_data[0] != 0) {
    MS_EXCEPTION(ValueError) << "For 'EmbeddingBagSparseGrad', the first element of offset should be 0.";
  }
  int64_t indices_num = static_cast<int64_t>(inputs[kIndex1]->size / sizeof(index_t));
  for (int i = 0; i < offset_num; i++) {
    if (grad_shape0 > offset_data[i]) {
      offset2bag_data[offset_data[i]] += 1;
    }
    if (offset_data[i] < 0 || offset_data[i] >= indices_num) {
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagSparseGrad', the element in offsets should be in [0, indices_lens).";
    }
  }

  if (offset2bag_shape.size() == 0) {
    offset2bag_data[0] -= 1;
    for (int i = 0; i < grad_shape0; i++) {
      if (i != 0) {
        offset2bag_data[i] += offset2bag_data[i - 1];
      }
    }
  } else {
    auto *offset2bag_data_ = reinterpret_cast<index_t *>(inputs[kIndex3]->addr);
    std::copy(offset2bag_data_, offset2bag_data_ + indices_shape0, offset2bag_data.begin());
  }

  std::vector<std::vector<scalar_t>> index_grad;
  index_select0<scalar_t, index_t>(grad_data, offset2bag_data, index_grad, num_features, indices_shape0);
  if (mode == kmean) {
    if (offset_shape[kIndex0] == 1) {
      for (int i = 0; i < indices_shape0; i++) {
        mul_vec_by_scalar<scalar_t>(index_grad[i], static_cast<scalar_t>(1) / static_cast<scalar_t>(indices_shape0));
      }
    } else {
      std::vector<std::vector<index_t>> selected_bag_size;
      index_select0<index_t, index_t>(bag_size_data, offset2bag_data, selected_bag_size, 1, indices_shape0);
      for (int i = 0; i < indices_shape0; i++) {
        mul_vec_by_scalar<scalar_t>(index_grad[i],
                                    static_cast<scalar_t>(1) / static_cast<scalar_t>(selected_bag_size[i][0]));
      }
    }
  }
  bool has_psw = (mode.compare(ksum)==0);
  if (has_psw) {
    auto *per_sample_weights_data = reinterpret_cast<scalar_t *>(inputs[kIndex4]->addr);
    for (int i = 0; i < indices_shape0; i++) {
      mul_vec_by_scalar<scalar_t>(index_grad[i], per_sample_weights_data[i]);
    }
  }

  auto loop = [&](int64_t start, int64_t end) {
    for (int i = start; i < end; i++) {
      auto cur_output_ptr = output_data + num_features * indices_data[i];
      auto cur_grad = index_grad[i];
      for (int j = 0; j < num_features; j++) {
        cur_output_ptr[j] += cur_grad[j];
      }
    }
  };
  ParallelLaunchAutoSearch(loop, indices_shape0, this, &parallel_search_info_);
  return true;
}

template <typename DATA_T>
bool EmbeddingBagSparseGradCpuKernelMod::EmbeddingBagSparseGrad_COMPUTE_CASE(
  const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {

  switch (indices_type) {
    case kNumberTypeInt32:
      return EmbeddingBagSparseGradCompute<DATA_T, int32_t>(inputs, outputs);
    case kNumberTypeInt64:
      return EmbeddingBagSparseGradCompute<DATA_T, int64_t>(inputs, outputs);
    default:
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagSparseGrad', indices_type must be in [{DT_INT32, DT_INT64}].";
      return false;
  }
}

template <typename T>
bool EmbeddingBagSparseGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &workspace,
                    const std::vector<kernel::AddressPtr> &outputs) {
  bool res = false;
  if (grad_type == kNumberTypeFloat32) {
    res = EmbeddingBagSparseGrad_COMPUTE_CASE<T>(inputs, outputs);
  } else if (grad_type == kNumberTypeFloat16) {
    res = EmbeddingBagSparseGrad_COMPUTE_CASE<T>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "For 'EmbeddingBagSparseGrad', the dtype of input grad should be float16 or float32.";
  }
  return res;
}

const std::vector<std::pair<KernelAttr, EmbeddingBagSparseGradCpuKernelMod::KernelRunFunc>> &EmbeddingBagSparseGradCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, EmbeddingBagSparseGradCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     &EmbeddingBagSparseGradCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &EmbeddingBagSparseGradCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16),
     &EmbeddingBagSparseGradCpuKernelMod::LaunchKernel<float16>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat16),
     &EmbeddingBagSparseGradCpuKernelMod::LaunchKernel<float16>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EmbeddingBagSparseGrad, EmbeddingBagSparseGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
