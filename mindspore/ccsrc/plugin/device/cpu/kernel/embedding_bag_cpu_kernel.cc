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
#include "plugin/device/cpu/kernel/embedding_bag_cpu_kernel.h"

#include <iostream>
#include <string>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kEmbeddingBagInputsNum = 4;
constexpr size_t kEmbeddingBagOutputsNum = 1;
constexpr size_t k_1D_shape = 1;
constexpr size_t k_2D_shape = 2;
const std::string kmode = "mode";
const std::string kinclude_last_offset = "include_last_offset";
const std::string kmean = "mean";
const std::string ksum = "sum";
const std::string kmax = "max";
}  // namespace

bool EmbeddingBagCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kEmbeddingBagInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kEmbeddingBagOutputsNum, kernel_name_);

  auto prim = base_operator->GetPrim();
  MS_EXCEPTION_IF_NULL(prim);

  if (prim->HasAttr(kmode)) {
    mode = GetValue<std::string>(prim->GetAttr(kmode));
  }
  if (prim->HasAttr(kinclude_last_offset)) {
    include_last_offset = GetValue<bool>(prim->GetAttr(kinclude_last_offset));
  }
  return MatchKernelFunc(base_operator, inputs, outputs);
}

int EmbeddingBagCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                     const std::vector<KernelTensorPtr> &outputs,
                                     const std::map<uint32_t, tensor::TensorPtr> &) {
  if (auto ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    return ret;
  }

  weight_shape = inputs[kIndex0]->GetDeviceShapeAdaptively();
  indices_shape = inputs[kIndex1]->GetDeviceShapeAdaptively();
  offsets_shape = inputs[kIndex2]->GetDeviceShapeAdaptively();
  psw_shape = inputs[kIndex3]->GetDeviceShapeAdaptively();

  input_dtype = inputs[kIndex0]->GetDtype();
  return KRET_OK;
}

template <typename T>
bool EmbeddingBagCpuKernelMod::EmbeddingBagCompute(const std::vector<AddressPtr> &inputs,
                                                   const std::vector<AddressPtr> &outputs) {
  int64_t num_embeddings = weight_shape[kIndex0];
  int64_t embedding_dim = weight_shape[kIndex1];
  int64_t indices_size = static_cast<int64_t>(indices_shape.size());

  // input indices check
  auto *indices_data = reinterpret_cast<int32_t *>(inputs[kIndex1]->addr);
  int64_t indices_num = static_cast<int64_t>(inputs[kIndex1]->size / sizeof(int32_t));
  for (int64_t i = 0; i < indices_num; i++) {
    if (!(indices_data[i] >= 0 && indices_data[i] < num_embeddings)) {
      MS_EXCEPTION(ValueError)
        << "For 'EmbeddingBag', the elements in indices should be in [0, num_embeddings(which is " << num_embeddings
        << ")).";
    }
  }

  std::vector<int32_t> fixed_offsets;

  if (indices_size == 2) {
    int64_t bag_num = indices_shape[kIndex0];
    int64_t bag_sizes = indices_shape[kIndex1];

    for (int64_t i = 0; i < bag_num; i++) {
      fixed_offsets.push_back(i * bag_sizes);
    }

    if (!include_last_offset) {
      fixed_offsets.push_back(bag_num * bag_sizes);
    }
  } else if (indices_size == 1) {
    auto *offset_data = reinterpret_cast<int32_t *>(inputs[kIndex2]->addr);
    int32_t offset_lens = offsets_shape[kIndex0];
    int64_t indices_lens = indices_shape[kIndex0];
    if (offset_data[0] != 0) {
      MS_EXCEPTION(ValueError) << "For 'EmbeddingBag', the first elements of offsets should be 0.";
    }
    for (int i = 0; i < offset_lens - 1; i++) {
      int32_t idx0 = offset_data[i];
      int32_t idx1 = offset_data[i + 1];
      if (idx0 > idx1) {
        MS_EXCEPTION(ValueError) << "For 'EmbeddingBag', the input offsets is non-monotonically-increasing.";
      }
      if (!(idx1 >= 0 && idx1 <= indices_lens)) {
        MS_EXCEPTION(ValueError) << "For 'EmbeddingBag', the element in offsets should be in [0, indices_lens(which is "
                                 << indices_lens << ")], but got element:" << idx1;
      }
    }
    for (int32_t i = 0; i < offset_lens; i++) {
      fixed_offsets.push_back(offset_data[i]);
    }

    if (!include_last_offset) {
      fixed_offsets.push_back(indices_lens);
    }
  }

  auto output_ptr = reinterpret_cast<T *>(outputs[kIndex0]->addr);

  if (fixed_offsets.size() == 1) {
    return true;
  }
  if (mode.compare(kmean) == 0) {
    auto loop = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        ComputeMeanBag(inputs, (output_ptr + i * embedding_dim), fixed_offsets[i], fixed_offsets[i + 1]);
      }
    };
    ParallelLaunchAutoSearch(loop, fixed_offsets.size() - 1, this, &parallel_search_info_);
  } else if (mode.compare(ksum) == 0) {
    auto loop = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        ComputeSumBag(inputs, (output_ptr + i * embedding_dim), fixed_offsets[i], fixed_offsets[i + 1]);
      }
    };
    ParallelLaunchAutoSearch(loop, fixed_offsets.size() - 1, this, &parallel_search_info_);
  } else if (mode.compare(kmax) == 0) {
    auto loop = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        ComputeMaxBag(inputs, (output_ptr + i * embedding_dim), fixed_offsets[i], fixed_offsets[i + 1]);
      }
    };
    ParallelLaunchAutoSearch(loop, fixed_offsets.size() - 1, this, &parallel_search_info_);
  }
  return true;
}

bool EmbeddingBagCpuKernelMod::ComputeMeanBag(const std::vector<AddressPtr> &inputs, float *output, int32_t start,
                                              int32_t end) {
  auto *weight_ptr = reinterpret_cast<float *>(inputs[kIndex0]->addr);
  int64_t embedding_dim = weight_shape[kIndex1];

  auto *indices_ptr = reinterpret_cast<int32_t *>(inputs[kIndex1]->addr);

  int32_t denominator = end - start;
  if (denominator == 0) {
    for (int64_t k = 0; k < embedding_dim; k++) {
      *(output + k) = static_cast<float>(0.0);
    }
    return true;
  } else {
    for (int64_t k = 0; k < embedding_dim; k++) {
      *(output + k) = 0.0;
    }

    for (int32_t j = start; j < end; j++) {
      auto weight_index = *(indices_ptr + j);
      for (int64_t k = 0; k < embedding_dim; k++) {
        *(output + k) += *(weight_ptr + weight_index * embedding_dim + k);
      }
    }

    for (int64_t k = 0; k < embedding_dim; k++) {
      *(output + k) /= denominator;
    }

    return true;
  }
}

bool EmbeddingBagCpuKernelMod::ComputeSumBag(const std::vector<AddressPtr> &inputs, float *output, int32_t start,
                                             int32_t end) {
  auto *weight_ptr = reinterpret_cast<float *>(inputs[kIndex0]->addr);
  int64_t embedding_dim = weight_shape[kIndex1];

  auto *indices_ptr = reinterpret_cast<int32_t *>(inputs[kIndex1]->addr);

  for (int64_t k = 0; k < embedding_dim; k++) {
    *(output + k) = 0.0;
  }
  int32_t denominator = end - start;
  if (denominator == 0) {
    for (int64_t k = 0; k < embedding_dim; k++) {
      *(output + k) = static_cast<float>(0.0);
    }
    return true;
  } else {
    auto psw_data = reinterpret_cast<float *>(inputs[kIndex3]->addr);
    for (int32_t j = start; j < end; j++) {
      auto psw_value = psw_data[j];
      auto weight_index = indices_ptr[j];
      for (int64_t k = 0; k < embedding_dim; k++) {
        auto item1 = weight_ptr[weight_index * embedding_dim + k];
        auto item2 = psw_value;
        auto item = item1 * item2;
        output[k] += item;
      }
    }
    return true;
  }
}

bool EmbeddingBagCpuKernelMod::ComputeMaxBag(const std::vector<AddressPtr> &inputs, float *output, int32_t start,
                                             int32_t end) {
  auto *weight_ptr = reinterpret_cast<float *>(inputs[kIndex0]->addr);
  int64_t embedding_dim = weight_shape[kIndex1];

  auto *indices_ptr = reinterpret_cast<int32_t *>(inputs[kIndex1]->addr);

  int32_t denominator = end - start;

  if (denominator == 0) {
    for (int64_t k = 0; k < embedding_dim; k++) {
      *(output + k) = static_cast<float>(0.0);
    }
    return true;
  } else {
    auto weight_index = *(indices_ptr + start);
    for (int64_t k = 0; k < embedding_dim; k++) {
      *(output + k) = *(weight_ptr + weight_index * embedding_dim + k);
    }

    for (int32_t j = start + 1; j < end; j++) {
      auto weight_index = *(indices_ptr + j);
      for (int64_t k = 0; k < embedding_dim; k++) {
        *(output + k) = (*(output + k) > *(weight_ptr + weight_index * embedding_dim + k))
                          ? *(output + k)
                          : *(weight_ptr + weight_index * embedding_dim + k);
      }
    }

    return true;
  }
}

template <typename T>
bool EmbeddingBagCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &workspace,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  bool res = false;
  if (input_dtype == kNumberTypeFloat32) {
    res = EmbeddingBagCompute<T>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "For 'EmbeddingBag', the dtype of input weight should be float32.";
  }
  return res;
}

const std::vector<std::pair<KernelAttr, EmbeddingBagCpuKernelMod::KernelRunFunc>>
  &EmbeddingBagCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, EmbeddingBagCpuKernelMod::KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
     &EmbeddingBagCpuKernelMod::LaunchKernel<float>},
  };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EmbeddingBag, EmbeddingBagCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
