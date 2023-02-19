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
#include "plugin/device/cpu/kernel/embedding_bag_dense_grad_cpu_kernel.h"
#include <iostream>
#include <string>
#include <algorithm>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kEmbeddingBagDenseGradInputsNum = 7;
constexpr size_t kEmbeddingBagDenseGradOutputsNum = 1;
constexpr size_t k_1D_shape = 1;
constexpr size_t k_2D_shape = 2;
const std::string kmode = "mode";
const std::string knum_weights = "num_weights";
const std::string kscale_grad_by_freq = "scale_grad_by_freq";
const std::string kmean = "mean";
const std::string ksum = "sum";
const std::string kmax = "max";

template <typename index_t>
struct sort_st {
  index_t index;
  index_t value;
};

template <typename index_t>
bool compare(sort_st<index_t> a,sort_st<index_t> b) {
  return a.value < b.value;
}
}  // namespace

bool EmbeddingBagDenseGradCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                             const std::vector<KernelTensorPtr> &inputs,
                                             const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmbeddingBagDenseGradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmbeddingBagDenseGradOutputsNum, kernel_name_);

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

int EmbeddingBagDenseGradCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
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
  maximum_indices_shape = inputs[kIndex6]->GetDeviceShapeAdaptively();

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
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the output should be 2D tensor."<<output_shape.size();
  }

  // if (grad_shape[kIndex0] != offset_shape[kIndex0]) {
  //   MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', the grad_shape[0] should be same with offset_shape[0].";
  // }

  // if (indices_shape[kIndex0] != offset2bag_shape[kIndex0]) {
  //   MS_EXCEPTION(ValueError) << "For '" << kernel_name_
  //                            << "', the indices_shape[0] should be same with offset2bag_shape[0].";
  // }
  if (mode.compare(ksum) == 0) {
    if (psw_shape != indices_shape) {
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagDenseGrad', when mode is \"sum\", the input per_sample_weights's shape should be the same with indices.";
    }
  }
  if (mode.compare(kmax) == 0) {
    if (bag_size_shape.size() != k_1D_shape) {
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                               << "', when mode is \"max\", the dim of bag_size should be 1.";
    }

    if (maximum_indices_shape.size() != k_2D_shape) {
      
      MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                               << "', when mode is \"max\", the dim of maximum_indices should be 2,  but is "<< maximum_indices_shape.size();
    }
  }

  grad_type = inputs[kIndex0]->GetDtype();
  indices_type = inputs[kIndex1]->GetDtype();
  offset_type = inputs[kIndex2]->GetDtype();
  offset2bag_type = inputs[kIndex3]->GetDtype();
  psw_type = inputs[kIndex4]->GetDtype();
  bag_size_type = inputs[kIndex5]->GetDtype();
  mi_type = inputs[kIndex6]->GetDtype();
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
  if (indices_type != mi_type) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_ << "', indices dtype should be same with maximum_indices.";
  }
  return KRET_OK;
}

template <typename T_IN, typename T_IDX>
int EmbeddingBagDenseGradCpuKernelMod::index_select0_nonzero(T_IN *input, T_IDX *indices,
                                                             std::vector<std::vector<T_IN>> &output, size_t len_row,
                                                             size_t len_idx) {
  int non_empty_num = 0;
  for (size_t i = 0; i < len_idx; i++) {
    if (indices[i] == 0) {
      continue;
    }
    non_empty_num++;
    auto cur_input_ptr = input + len_row * i;
    std::vector<T_IN> cur_row(cur_input_ptr, cur_input_ptr + len_row);
    output.push_back(cur_row);
  }
  return non_empty_num;
}

template <typename scalar_t>
void EmbeddingBagDenseGradCpuKernelMod::embedding_axpy(int64_t n, const scalar_t &_a, const void *_x, int64_t incx,
                                                       void *_y, int64_t incy) {
  if (n == 1) {
    incy = 1;
    incx = 1;
  }
  auto x = static_cast<const scalar_t *>(_x);
  auto y = static_cast<scalar_t *>(_y);
  for (int64_t i = 0; i < n; i++) {
    y[i * incy] += _a * x[i * incx];
  }
}

template <typename index_t>
std::vector<index_t> EmbeddingBagDenseGradCpuKernelMod::compute_counts(int64_t num_weights1,
                                                                              index_t *indices_data,
                                                                              int64_t indices_length) {
  std::vector<index_t> counts(num_weights1, 0);
  for (int i = 0; i < indices_length; i++) {
    counts[indices_data[i]] += 1;
  }
  return counts;
}

template <typename index_t>
std::vector<index_t> EmbeddingBagDenseGradCpuKernelMod::compute_counts_uniq(int64_t num_weights1,
                                                                                   index_t *indices_data,
                                                                                   int64_t indices_length,
                                                                                   const std::vector<index_t> &counts) {
  std::vector<index_t> counts_uniq;
  counts_uniq.reserve(num_weights1);
  int64_t index = 0;
  for (int64_t i = 0; i < indices_length; i += counts[indices_data[i]]) {
    counts_uniq.push_back(counts[indices_data[i]]);
    if (index > 0) {
      counts_uniq[index] += counts_uniq[index - 1];
    }
    index++;
  }

  return counts_uniq;
}

template <typename scalar_t, typename index_t>
bool EmbeddingBagDenseGradCpuKernelMod::EmbeddingBagDenseGradSumMeanCompute(
  const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs,
  std::vector<index_t> offset2bag_datas) {
  int64_t numel = indices_shape[kIndex0];
  int64_t offset0 = offset_shape[kIndex0];
  int64_t grad1 = grad_shape[kIndex1];
  auto *grad_data = reinterpret_cast<scalar_t *>(inputs[kIndex0]->addr);
  auto *indices_data = reinterpret_cast<index_t *>(inputs[kIndex1]->addr);
  auto *offsets_data = reinterpret_cast<index_t *>(inputs[kIndex2]->addr);
  auto *per_sample_weights_datas = reinterpret_cast<scalar_t *>(inputs[kIndex4]->addr);
  auto *output_data = reinterpret_cast<scalar_t *>(outputs[kIndex0]->addr);

  // std::sort(indices_data, indices_data + numel);
  auto *zeroed_data = new index_t[numel]();
  scalar_t *per_sample_weights_data = new scalar_t[numel];
  std::vector <sort_st<index_t>> sort_array(numel);
  for(int64_t i = 0; i < numel; ++i){
    sort_array[i].index = i;
    sort_array[i].value = indices_data[i];
  }
  std::sort(sort_array.begin(), sort_array.end(), compare<index_t>);
  for(int64_t i = 0;i < numel; ++i){
      indices_data[i] = sort_array[i].value;
      zeroed_data[i] = sort_array[i].index;
  }
  std::vector<index_t> offset2bag_data;
  for (int64_t i = 0; i < numel; i++) {
    offset2bag_data.push_back(offset2bag_datas[zeroed_data[i]]);
    per_sample_weights_data[i] = per_sample_weights_datas[zeroed_data[i]];
  }

  auto counts = compute_counts<index_t>(num_weights, indices_data, numel);
  auto next_unique_index_idx = compute_counts_uniq<index_t>(num_weights, indices_data, numel, counts);
  bool has_psw = mode.compare(ksum) == 0;

  auto loop = [&](int64_t start, int64_t end) {
    for (auto i = start; i < end; i++) {
      int64_t start = i == 0 ? 0 : next_unique_index_idx[i - 1];
      int64_t index = indices_data[start];
      for (int64_t j = start; j < next_unique_index_idx[i]; j++) {
        double scale = 1.0;
        int64_t source = offset2bag_data[j];
        scale = has_psw ? static_cast<double>(per_sample_weights_data[j]) : 1;
        scale = scale_grad_by_freq ? scale / counts[indices_data[i]] : scale;

        if (mode == kmean) {
          if (offset0 == 1) {
            scale /= numel;
          } else {
            if (source == offset0 - 1) {
              scale /= numel - offsets_data[offset0 - 1];
            } else {
              scale /= offsets_data[source + 1] - offsets_data[source];
            }
          }
        }
        embedding_axpy<scalar_t>(grad1, static_cast<scalar_t>(scale), grad_data + grad1 * source, 1,
                                 output_data + grad1 * index, 1);
      }
    }
  };
  ParallelLaunchAutoSearch(loop, static_cast<int64_t>(next_unique_index_idx.size()), this, &parallel_search_info_);
  return true;
}

template <typename scalar_t, typename index_t>
bool EmbeddingBagDenseGradCpuKernelMod::EmbeddingBagDenseGradCompute(const std::vector<AddressPtr> &inputs,
                                                                     const std::vector<AddressPtr> &outputs) {
  int64_t grad_shape0 = grad_shape[kIndex0];
  int64_t grad_shape1 = grad_shape[kIndex1];
  int64_t bag_size_shape0 = bag_size_shape[kIndex0];

  auto *gd = reinterpret_cast<scalar_t *>(inputs[kIndex0]->addr);
  auto *indices_data = reinterpret_cast<index_t *>(inputs[kIndex1]->addr);
  auto *bs = reinterpret_cast<index_t *>(inputs[kIndex5]->addr);
  auto *mi = reinterpret_cast<index_t *>(inputs[kIndex6]->addr);
  auto *output_data = reinterpret_cast<scalar_t *>(outputs[kIndex0]->addr);
  int64_t indices_num = static_cast<int64_t>(inputs[kIndex1]->size / sizeof(index_t));
  
  memset_s(output_data, sizeof(scalar_t) * grad_shape1 * num_weights, 0, sizeof(scalar_t) * grad_shape1 * num_weights);
  std::vector<index_t> offset2bag_data(indices_num, 0);
  for (int i = 0; i < indices_num; i++) {
    if (indices_data[i] < 0 || indices_data[i] >= num_weights) {
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagDenseGrad', the element in indices should be in [0, num_embeddings (which is "<<num_weights<<") ).";
    }
  }
  auto *offset_data = reinterpret_cast<index_t *>(inputs[kIndex2]->addr);
  auto offset_num = offset_shape[0];
  if (offset_data[0] != 0) {
    MS_EXCEPTION(ValueError) << "For 'EmbeddingBagDenseGrad', the first element of offset should be 0.";
  }
  for (int i = 0; i < offset_num; i++) {
    if (grad_shape0 > offset_data[i]) {
      offset2bag_data[offset_data[i]] += 1;
    }
    if (offset_data[i] < 0 || offset_data[i] >= indices_num) {
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagDenseGrad', the element in offsets should be in [0, indices_lens (which is "<<indices_num<<") ).";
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
    for (int i = 0; i < indices_num; i++) {
      offset2bag_data[i] = offset2bag_data_[i];
    }
  }

  std::vector<std::vector<index_t>> nonempty_max_indices;
  std::vector<std::vector<scalar_t>> nonempty_grad;
  if (mode.compare(kmax) == 0) {
    index_select0_nonzero<index_t, index_t>(mi, bs, nonempty_max_indices, grad_shape1, bag_size_shape0);
    int k = index_select0_nonzero<scalar_t, index_t>(gd, bs, nonempty_grad, grad_shape1, bag_size_shape0);
    auto loop = [&](int64_t start, int64_t end) {
      for (int64_t dim = start; dim < end; dim++) {
        for (int64_t i = 0; i < k; i++) {
          output_data[nonempty_max_indices[i][dim] * grad_shape1 + dim] += nonempty_grad[i][dim];
        }
      }
    };
    ParallelLaunchAutoSearch(loop, grad_shape1, this, &parallel_search_info_);
  } else {
    return EmbeddingBagDenseGradSumMeanCompute<scalar_t, index_t>(inputs, outputs, offset2bag_data);
  }
  return true;
}

template <typename DATA_T>
bool EmbeddingBagDenseGradCpuKernelMod::EmbeddingBagDenseGrad_COMPUTE_CASE(const std::vector<AddressPtr> &inputs,
                                                                           const std::vector<AddressPtr> &outputs) {
  switch (indices_type) {
    case kNumberTypeInt32:
      return EmbeddingBagDenseGradCompute<DATA_T, int32_t>(inputs, outputs);
    case kNumberTypeInt64:
      return EmbeddingBagDenseGradCompute<DATA_T, int64_t>(inputs, outputs);
    default:
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBagDenseGrad', indices_type must be in [int32, int64].";
      return false;
  }
}

template <typename T>
bool EmbeddingBagDenseGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                     const std::vector<kernel::AddressPtr> &workspace,
                                                     const std::vector<kernel::AddressPtr> &outputs) {
  bool res = false;
  if (grad_type == kNumberTypeFloat32) {
    res = EmbeddingBagDenseGrad_COMPUTE_CASE<T>(inputs, outputs);
  } else if (grad_type == kNumberTypeFloat16) {
    res = EmbeddingBagDenseGrad_COMPUTE_CASE<T>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "For 'EmbeddingBagDenseGrad', the dtype of input grad should be float16 or float32.";
  }
  return res;
}

const std::vector<std::pair<KernelAttr, EmbeddingBagDenseGradCpuKernelMod::KernelRunFunc>> &EmbeddingBagDenseGradCpuKernelMod::GetFuncList()
  const {
  static const std::vector<std::pair<KernelAttr, EmbeddingBagDenseGradCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     &EmbeddingBagDenseGradCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &EmbeddingBagDenseGradCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16),
     &EmbeddingBagDenseGradCpuKernelMod::LaunchKernel<float16>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat16),
     &EmbeddingBagDenseGradCpuKernelMod::LaunchKernel<float16>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EmbeddingBagDenseGrad, EmbeddingBagDenseGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
