/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/cond_raise_cpu_kernel.h"
#include <functional>
#include <algorithm>
#include <utility>
#include <string>
#include <complex>
#include "ir/tensor.h"
#include "ops/ops_func_impl/cond_raise.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace kernel {
constexpr size_t kIndex0 = 0;
constexpr size_t kIndex1 = 1;
constexpr size_t kExceptionInfoTupleBeginIndex = 2;
using mindspore::tensor::Tensor;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

bool CondRaiseCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  for (size_t i = kExceptionInfoTupleBeginIndex; i < inputs.size(); ++i) {
    TypeId type = inputs[i]->dtype_id();
    (void)data_types_.emplace_back(type);
  }
  return true;
}

int CondRaiseCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  auto ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  input_sizes_.clear();
  input_shapes_.clear();
  input_info_.clear();
  for (size_t i = kExceptionInfoTupleBeginIndex; i < inputs.size(); ++i) {
    MS_EXCEPTION_IF_NULL(inputs[i]);
    auto input_shape = inputs[i]->GetShapeVector();
    (void)input_shapes_.emplace_back(input_shape);
    int64_t size = input_shape.empty() ? 0 : 1;
    for (size_t j = 0; j < input_shape.size(); ++j) {
      size *= input_shape[j];
    }
    auto type_id = inputs[i]->dtype_id();
    size_t unit_size = UnitSizeInBytes(type_id);
    auto size_in_byte = std::accumulate(input_shape.begin(), input_shape.end(), unit_size, std::multiplies<size_t>());
    (void)input_sizes_.emplace_back(LongToSize(size));
    input_info_.push_back(std::make_tuple(size_in_byte, type_id));
  }
  return ret;
}

bool CondRaiseCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                   const std::vector<KernelTensor *> &) {
  bool cond = inputs[kIndex0]->GetValueWithCheck<bool>();
  std::string exception_type = inputs[kIndex1]->GetValueWithCheck<std::string>();
  if (cond) {
    std::ostringstream oss;
    for (size_t i = kExceptionInfoTupleBeginIndex; i < inputs.size(); ++i) {
      TypeId dtype = data_types_[i];
      auto iter = func_map_.find(dtype);
      if (iter == func_map_.end()) {
        std::vector<std::string> all_types;
        std::for_each(func_map_.begin(), func_map_.end(),
                      [&all_types](auto iter) { all_types.push_back(TypeIdToString(iter.first)); });
        MS_LOG(ERROR) << "CondRaise supported data type are " << all_types << ", but got the '" << i
                      << "' input data type is " << TypeIdToString(dtype);
        return false;
      }
      kernel_func_ = iter->second;
      kernel_func_(this, i, inputs, oss);
    }
    auto iter = exception_types_map.find(exception_type);
    if (iter == exception_types_map.end()) {
      MS_EXCEPTION(ValueError) << "Unsupported exception type: " << exception_type
                               << ". Raise only support some Python standard exception types: "
                               << SupportedExceptionsToString();
    }
    MS_EXCEPTION(iter->second) << oss.str();
  }
  return true;
}

template <typename T>
void CondRaiseCpuKernelMod::LaunchKernel(size_t index, const std::vector<kernel::KernelTensor *> &inputs,
                                         std::ostringstream &oss) {
  if (input_sizes_[index] == 0) {
    auto num = reinterpret_cast<T *>(inputs[index]->device_ptr());
    if constexpr (std::is_same<T, char>::value) {
      size_t str_len = inputs[index]->size();
      // Avoid memory reuse with dirty data.
      num[str_len - 1] = '\0';
      oss << num;
    } else {
      oss << *num;
    }
  } else {
    TypeId type_id = std::get<1>(input_info_[index]);
    Tensor tensor(data_types_[index], input_shapes_[index], inputs[index]->device_ptr(),
                  input_sizes_[index] * sizeof(T));
    if (value_type_.count(index) > 0) {
      // not a tensor
      auto out = tensor.data().ToString(type_id, input_shapes_[index], true);
      if (value_type_[index] != 0) {
        // tuple, not scalar
        (void)std::replace(out.begin(), out.end(), '[', '(');
        (void)std::replace(out.begin(), out.end(), ']', ')');
      }
      oss << out;
    } else {
      oss << tensor.ToStringNoLimit();
    }
  }
}

std::map<TypeId, CondRaiseCpuKernelMod::CondRaiseFunc> CondRaiseCpuKernelMod::func_map_ = {
  {kNumberTypeBool, &CondRaiseCpuKernelMod::LaunchKernel<bool>},
  {kNumberTypeInt8, &CondRaiseCpuKernelMod::LaunchKernel<int8_t>},
  {kNumberTypeInt16, &CondRaiseCpuKernelMod::LaunchKernel<int16_t>},
  {kNumberTypeInt32, &CondRaiseCpuKernelMod::LaunchKernel<int32_t>},
  {kNumberTypeInt64, &CondRaiseCpuKernelMod::LaunchKernel<int64_t>},
  {kNumberTypeUInt8, &CondRaiseCpuKernelMod::LaunchKernel<uint8_t>},
  {kNumberTypeUInt16, &CondRaiseCpuKernelMod::LaunchKernel<uint16_t>},
  {kNumberTypeUInt32, &CondRaiseCpuKernelMod::LaunchKernel<uint32_t>},
  {kNumberTypeUInt64, &CondRaiseCpuKernelMod::LaunchKernel<uint64_t>},
  {kNumberTypeFloat16, &CondRaiseCpuKernelMod::LaunchKernel<float16>},
  {kNumberTypeFloat32, &CondRaiseCpuKernelMod::LaunchKernel<float>},
  {kNumberTypeFloat64, &CondRaiseCpuKernelMod::LaunchKernel<double>},
  {kObjectTypeString, &CondRaiseCpuKernelMod::LaunchKernel<char>},
  {kNumberTypeComplex64, &CondRaiseCpuKernelMod::LaunchKernel<complex64>},
  {kNumberTypeComplex128, &CondRaiseCpuKernelMod::LaunchKernel<complex128>},
};

std::vector<KernelAttr> CondRaiseCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {KernelAttr().AddSkipCheckAttr(true)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CondRaise, CondRaiseCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
