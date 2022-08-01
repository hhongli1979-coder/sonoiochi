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
#include "backend/common/optimizer/const_input_to_attr_factory.h"

#include "kernel/oplib/oplib.h"
#include "include/common/utils/utils.h"
#include "utils/log_adapter.h"

namespace mindspore::opt {
RegisterHelper::RegisterHelper(const string &op_name, const string &device_name, bool is_dynamic_shape) {
  op_name_ = op_name;
  target_op_name_ = op_name;
  ConstInputToAttrRegister::GetInstance().RegConstToAttrInfo(op_name, device_name, is_dynamic_shape, *this);
}

ConstInputToAttrRegister &ConstInputToAttrRegister::GetInstance() {
  static ConstInputToAttrRegister inst;
  return inst;
}

std::string ConstInputToAttrRegister::GenerateKey(const std::string &op_name, const std::string &device_name,
                                                  bool is_dynamic_shape) {
  if (device_name != kCPUDevice && device_name != kGPUDevice && device_name != kAscendDevice) {
    MS_LOG(ERROR) << "Backend type is error, " << device_name;
  }
  std::string is_dynamic_shape_str = is_dynamic_shape ? "true" : "false";
  return std::string(op_name + device_name + is_dynamic_shape_str);
}

void ConstInputToAttrRegister::RegConstToAttrInfo(const std::string &op_name, const std::string &device_name,
                                                  bool is_dynamic_shape, const RegisterHelper reg_info) {
  auto key = GenerateKey(op_name, device_name, is_dynamic_shape);
  auto find = reg_info_map_.find(key);
  if (find != reg_info_map_.end()) {
    MS_LOG(ERROR) << "This key (" << key << ")"
                  << " has been registered.";
    return;
  }
  MS_LOG(DEBUG) << "Reg Const input to attr info: " << key;
  reg_info_map_.insert(std::make_pair(key, reg_info));
}

RegisterHelper *ConstInputToAttrRegister::GetConstToAttrInfo(const std::string &op_name, const std::string &device_name,
                                                             bool is_dynamic_shape) const {
  auto key = GenerateKey(op_name, device_name, is_dynamic_shape);
  auto iter = reg_info_map_.find(key);
  if (iter == reg_info_map_.end()) {
    MS_LOG(ERROR) << "Can't find const input to attr info for op " << op_name << " on " << device_name
                  << " when dynamic shape is " << is_dynamic_shape;
    return nullptr;
  }
  return const_cast<RegisterHelper *>(&iter->second);
}

ConstInputToAttrRegister::DeprecatedRegisterHelper::DeprecatedRegisterHelper(const string &name,
                                                                             const string &device_name,
                                                                             bool is_dynamic_shape, int len, ...) {
  mindspore::HashSet<size_t> input_to_attr;
  input_to_attr.reserve(static_cast<size_t>(IntToUint(len)));
  va_list var_ptr;
  va_start(var_ptr, len);
  for (int i = 0; i < len; ++i) {
    (void)input_to_attr.insert(static_cast<size_t>(IntToUint(va_arg(var_ptr, int))));
  }
  va_end(var_ptr);
  RegisterHelper reg_info(name, device_name, is_dynamic_shape);
  for (auto& index:input_to_attr) {
    reg_info.SetInputAttrInfo(index);
  }
  ConstInputToAttrRegister::GetInstance().RegConstToAttrInfo(name, device_name, is_dynamic_shape, reg_info);
}
}  // namespace mindspore::opt
