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

#include "plugin/device/cpu/kernel/index_put_cpu_kernel.h"

#include <algorithm>
#include <complex>
#include <functional>
#include <string>

#include "mindspore/core/ops/index_put.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kIndexPutInputsNum = 3;
constexpr size_t kIndexPutOutputsNum = 1;
}  // namespace

std::vector<std::vector<int64_t>> IndexPutCpuKernelMod::transpose(
    std::vector<std::vector<int64_t>> &A) const {
  std::vector<std::vector<int64_t>> v;
  if (A.empty()) return std::vector<std::vector<int64_t>>();
  for (int64_t i = 0; (size_t)i < A[0].size(); ++i) {
    std::vector<int64_t> k;
    for (int64_t j = 0; (size_t)j < A.size(); ++j) {
      k.push_back(A[j][i]);
    }
    v.push_back(k);
  }
  return v;
}

int64_t IndexPutCpuKernelMod::multiplicative(std::vector<int64_t> &tensorshapes,
                                             int64_t start, int64_t end) {
  int64_t result = 1;
  for (int64_t i = start; i < end; i++) {
    result *= tensorshapes[i];
  }
  return result;
}

bool IndexPutCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                const std::vector<KernelTensorPtr> &inputs,
                                const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::IndexPut>(base_operator);
  kernel_name_ = kernel_ptr->name();
  x1_shape_ = inputs[kInputIndex0]->GetShapeVector();
  auto type_id = inputs[kInputIndex0]->GetDtype();
  input_info_.push_back(type_id);
  x2_shape_ = inputs[kInputIndex1]->GetShapeVector();
  type_id = inputs[kInputIndex1]->GetDtype();
  input_info_.push_back(type_id);
  for (size_t i = 2; i < inputs.size(); i++) {
    indices_shape_.push_back(inputs[i]->GetShapeVector()[0]);
    type_id = inputs[i]->GetDtype();
    input_info_.push_back(type_id);
  }
  accumulate = GetValue<int64_t>(base_operator->GetAttr("accumulate"));
  return true;
}

void IndexPutCpuKernelMod::CheckParams() {
  if (input_info_[0] != input_info_[1]) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the 'x1' and 'x2' must have the same type, but x1 "
                         "got typeid with"
                      << input_info_[0] << " and x2 got typeid with"
                      << input_info_[1];
  }
  if (x1_shape_.size() < indices_shape_.size()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << ", size of 'indices' must not be greater than size of "
                         "'x1' in dimension, but got "
                      << indices_shape_.size() << " vs " << x1_shape_.size();
  }
  if (x2_shape_.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << ", size of 'x2' must be 1, but got "
                      << x2_shape_.size();
  }
  int64_t maxnum = 0;
  for (size_t i = 0; i < indices_shape_.size(); i++) {
    if (maxnum < indices_shape_[i]) {
      maxnum = indices_shape_[i];
    }
  }
  if (x2_shape_[0] != 1 && x2_shape_[0] != maxnum) {
    MS_LOG(EXCEPTION)
        << "For '" << kernel_name_
        << ", The dimension for X2 must be either 1 or indices, but got "
        << x2_shape_[0];
  }
}

template <typename T, typename T0>
bool IndexPutCpuKernelMod::LaunchKernel(
    const std::vector<kernel::AddressPtr> &inputs,
    const std::vector<kernel::AddressPtr> &outputs) {
  auto *x1 = reinterpret_cast<T *>(inputs[kInputIndex0]->addr);
  auto *x2 = reinterpret_cast<T *>(inputs[kInputIndex1]->addr);
  auto *y = reinterpret_cast<T *>(outputs[kOutputIndex0]->addr);
  auto tensorshapes = x1_shape_;
  auto shapes_size = tensorshapes.size();
  int64_t nums = x2_shape_[0];
  std::vector<std::vector<int64_t>> indices_value;
  for (uint32_t i = 2; i < inputs.size(); i++) {
    auto *linetensor = reinterpret_cast<T0 *>(inputs[i]->addr);
    std::vector<int64_t> iline;
    for (int64_t j = 0; j < indices_shape_[i - 2]; j++) {
      iline.push_back(linetensor[j]);
    }
    indices_value.push_back(iline);
  }
  std::vector<T> values;
  for (int64_t i = 0; i < nums; i++) {
    values.push_back(x2[i]);
  }
  uint64_t maxl = 0;
  for (uint64_t i = 0; i < indices_value.size(); i++) {
    if (indices_value[i].size() > maxl) {
      maxl = indices_value[i].size();
    }
  }
  for (uint64_t i = 0; i < indices_value.size(); i++) {
    if (indices_value[i].size() < maxl) {
      while (indices_value[i].size() != maxl) {
        indices_value[i].push_back(indices_value[i][0]);
      }
    }
  }
  std::vector<std::vector<int64_t>> rindices_value;
  if (indices_value.size() < tensorshapes.size()) {
    int64_t n = transpose(indices_value).size();
    for (size_t i = 0; i < (shapes_size - indices_value.size()); ++i) {
      n *= tensorshapes[shapes_size - i - 1];
    }
    std::vector<std::vector<int64_t>> tindices_value(
        n, std::vector<int64_t>(shapes_size));
    indices_value = transpose(indices_value);
    for (int64_t i = 0; (size_t)i < transpose(indices_value).size(); ++i) {
      for (int64_t j = 0; (size_t)j < tindices_value.size(); ++j) {
        tindices_value[j][i] =
            indices_value[j / (n / (indices_value).size())][i];
      }
    }
    for (int64_t i = transpose(indices_value).size();
         (size_t)i < tensorshapes.size(); i++) {
      for (int64_t j = 0; j < n; j++) {
        tindices_value[j][i] = j % tensorshapes[i];
      }
    }
    rindices_value = tindices_value;
  } else {
    rindices_value = transpose(indices_value);
  }
  size_t datali = rindices_value.size();
  uint64_t datacol = transpose(rindices_value).size();
  if (nums == 1) {
    while (values.size() != datali) {
      values.push_back(values[0]);
    }
  }
  for (int64_t i = 0; i < multiplicative(tensorshapes, 0, shapes_size); i++) {
    y[i] = x1[i];
  }
  std::vector<int64_t> offset(datali, 0);
  for (int64_t i = 0; (size_t)i < datali; ++i) {
    for (int64_t j = 0; (size_t)j < datacol; ++j) {
      offset[i] += rindices_value[i][j] *
                   multiplicative(tensorshapes, j + 1, shapes_size);
    }
  }
  if (accumulate == 1) {
    for (int64_t i = 0; (size_t)i < datali; i++) {
      y[offset[i]] += values[i];
    }
  } else {
    for (int64_t i = 0; (size_t)i < datali; i++) {
      y[offset[i]] = values[i];
    }
  }
  return true;
}

bool IndexPutCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs,
                                  const std::vector<AddressPtr> &workspace,
                                  const std::vector<AddressPtr> &outputs) {
  CheckParams();
  if (input_info_[2] == kNumberTypeInt32) {
    switch (input_info_[0]) {
      case kNumberTypeFloat16: {
        LaunchKernel<float16, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeFloat32: {
        LaunchKernel<float, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeFloat64: {
        LaunchKernel<double, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt32: {
        LaunchKernel<int32_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt8: {
        LaunchKernel<uint8_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt16: {
        LaunchKernel<int16_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt8: {
        LaunchKernel<int8_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeComplex64: {
        LaunchKernel<std::complex<float>, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt64: {
        LaunchKernel<int64_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt16: {
        LaunchKernel<uint16_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeComplex128: {
        LaunchKernel<std::complex<double>, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt32: {
        LaunchKernel<uint32_t, int32_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt64: {
        LaunchKernel<uint64_t, int32_t>(inputs, outputs);
        break;
      }
      default:
        MS_LOG(EXCEPTION) << "For '" << kernel_name_
                          << "', the inouts  cannot be" << input_info_[0]
                          << ",please check!";
    }
  } else if (input_info_[2] == kNumberTypeInt64) {
    switch (input_info_[0]) {
      case kNumberTypeFloat16: {
        LaunchKernel<float16, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeFloat32: {
        LaunchKernel<float, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeFloat64: {
        LaunchKernel<double, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt32: {
        LaunchKernel<int32_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt8: {
        LaunchKernel<uint8_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt16: {
        LaunchKernel<int16_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt8: {
        LaunchKernel<int8_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeComplex64: {
        LaunchKernel<std::complex<float>, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeInt64: {
        LaunchKernel<int64_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt16: {
        LaunchKernel<uint16_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeComplex128: {
        LaunchKernel<std::complex<double>, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt32: {
        LaunchKernel<uint32_t, int64_t>(inputs, outputs);
        break;
      }
      case kNumberTypeUInt64: {
        LaunchKernel<uint64_t, int64_t>(inputs, outputs);
        break;
      }
      default:
        MS_LOG(EXCEPTION) << "For '" << kernel_name_
                          << "', the id in inputs cannot be" << input_info_[0]
                          << ",please check!";
    }
  } else {
    MS_LOG(EXCEPTION) << "For this'" << kernel_name_
                      << "', the typeid in indices must be 34 or 35, but got "
                      << input_info_[2];
  }
  return true;
}

const std::vector<std::pair<KernelAttr, IndexPutCpuKernelMod::KernelRunFunc>>
    &IndexPutCpuKernelMod::GetFuncList() const {
  static const std::vector<
      std::pair<KernelAttr, IndexPutCpuKernelMod::KernelRunFunc>>
      func_list = {
          {KernelAttr().AddSkipCheckAttr(true), &IndexPutCpuKernelMod::Launch},
      };
  return func_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, IndexPut, IndexPutCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
