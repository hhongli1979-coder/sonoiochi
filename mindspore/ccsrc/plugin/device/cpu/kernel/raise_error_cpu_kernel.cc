/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/raise_error_cpu_kernel.h"
#include <functional>
#include <algorithm>
#include <utility>
#include <string>
#include <complex>
#include <sstream>
#include "ir/tensor.h"
#include "ops/raise_error.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace kernel {
using mindspore::tensor::Tensor;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

bool RaiseErrorCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();
  for (size_t i = 0; i < inputs.size(); ++i) {
    TypeId type = inputs[i]->GetDtype();
    (void)data_types_.emplace_back(type);
  }
  auto kernel_ptr = std::dynamic_pointer_cast<ops::RaiseError>(base_operator);
  error_type_ = kernel_ptr->get_error_type();
  if (kernel_ptr->HasAttr(ops::kValueType)) {
    auto value_type = kernel_ptr->get_value_type();
    auto value_type_pos = kernel_ptr->get_value_type_pos();
    for (size_t i = 0; i < value_type.size(); i++) {
      value_type_[value_type_pos[i]] = value_type[i];
    }
  }

  return true;
}

int RaiseErrorCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  auto ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != KRET_OK) {
    return ret;
  }
  input_sizes_.clear();
  input_info_.clear();
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto size = input_shapes_[i].empty() ? 0 : SizeOf(input_shapes_[i]);
    (void)input_sizes_.emplace_back(size);
    auto type_id = inputs[i]->GetDtype();
    size_t unit_size = UnitSizeInBytes(type_id);
    auto size_in_byte = unit_size * size;
    input_info_.push_back(std::make_tuple(size_in_byte, type_id));
  }
  return ret;
}

bool RaiseErrorCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                    const std::vector<AddressPtr> &) {
  std::string msg;
  for (size_t i = 0; i < inputs.size(); ++i) {
    TypeId dtype = data_types_[i];
    auto iter = func_map_.find(dtype);
    if (iter == func_map_.end()) {
      std::vector<std::string> all_types;
      std::for_each(func_map_.begin(), func_map_.end(),
                    [&all_types](auto iter) { all_types.push_back(TypeIdToString(iter.first)); });
      MS_LOG(ERROR) << "RaiseError supported data type are " << all_types << ", but got the '" << i
                    << "' input data type is " << TypeIdToString(dtype);
      return false;
    }
    kernel_func_ = iter->second;
    msg.append(kernel_func_(this, i, inputs));
  }
  MS_EXCEPTION(ValueError) << msg;
  return true;
}

template <typename T>
std::string RaiseErrorCpuKernelMod::ConvertToString(size_t index, const std::vector<kernel::AddressPtr> &inputs) {
  std::stringstream ss;
  if (input_sizes_[index] == 0) {
    auto num = reinterpret_cast<T *>(inputs[index]->addr);
    if constexpr (std::is_same<T, char>::value) {
      size_t str_len = inputs[index]->size;
      // Avoid memory reuse with dirty data.
      num[str_len - 1] = '\0';
      ss << num;
    } else {
      ss << *num;
    }
  } else {
    TypeId type_id = std::get<1>(input_info_[index]);
    Tensor tensor(data_types_[index], input_shapes_[index], inputs[index]->addr, input_sizes_[index] * sizeof(T));
    if (value_type_.count(index) > 0) {
      // not a tensor
      auto out = tensor.data().ToString(type_id, input_shapes_[index], true);
      if (value_type_[index] != 0) {
        // tuple, not scalar
        (void)std::replace(out.begin(), out.end(), '[', '(');
        (void)std::replace(out.begin(), out.end(), ']', ')');
      }
      ss << out;
    } else {
      ss << tensor.ToStringNoLimit();
    }
  }
  return ss.str();
}

std::map<TypeId, RaiseErrorCpuKernelMod::RaiseErrorFunc> RaiseErrorCpuKernelMod::func_map_ = {
  {kNumberTypeBool, &RaiseErrorCpuKernelMod::ConvertToString<bool>},
  {kNumberTypeInt8, &RaiseErrorCpuKernelMod::ConvertToString<int8_t>},
  {kNumberTypeInt16, &RaiseErrorCpuKernelMod::ConvertToString<int16_t>},
  {kNumberTypeInt32, &RaiseErrorCpuKernelMod::ConvertToString<int32_t>},
  {kNumberTypeInt64, &RaiseErrorCpuKernelMod::ConvertToString<int64_t>},
  {kNumberTypeUInt8, &RaiseErrorCpuKernelMod::ConvertToString<uint8_t>},
  {kNumberTypeUInt16, &RaiseErrorCpuKernelMod::ConvertToString<uint16_t>},
  {kNumberTypeUInt32, &RaiseErrorCpuKernelMod::ConvertToString<uint32_t>},
  {kNumberTypeUInt64, &RaiseErrorCpuKernelMod::ConvertToString<uint64_t>},
  {kNumberTypeFloat16, &RaiseErrorCpuKernelMod::ConvertToString<float16>},
  {kNumberTypeFloat32, &RaiseErrorCpuKernelMod::ConvertToString<float>},
  {kNumberTypeFloat64, &RaiseErrorCpuKernelMod::ConvertToString<double>},
  {kObjectTypeString, &RaiseErrorCpuKernelMod::ConvertToString<char>},
  {kNumberTypeComplex64, &RaiseErrorCpuKernelMod::ConvertToString<complex64>},
  {kNumberTypeComplex128, &RaiseErrorCpuKernelMod::ConvertToString<complex128>},
};

std::vector<KernelAttr> RaiseErrorCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {KernelAttr().AddSkipCheckAttr(true)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, RaiseError, RaiseErrorCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
