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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_COMMON_CONST_INPUT_TO_ATTR_FACTORY_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_COMMON_CONST_INPUT_TO_ATTR_FACTORY_H_
#include <string>
#include <vector>
#include <utility>
#include <memory>
#include <map>

#include "ir/anf.h"
#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "utils/ms_utils.h"
#include "utils/ms_context.h"
#include "include/backend/visible.h"

namespace mindspore::opt {
class InputAttrInfo {
 public:
  explicit InputAttrInfo(const size_t input_index, const std::string attr_name, const std::string attr_data_type)
      : input_index_(input_index), attr_name_(attr_name), attr_data_type_(attr_data_type) {}
  virtual ~InputAttrInfo() = default;

  size_t input_index_;
  std::string attr_name_;
  std::string attr_data_type_;
};

class RegisterHelper {
 public:
  explicit RegisterHelper(const std::string &op_name = "", const std::string &device_name = "",
                          bool is_dynamic_shape = false);
  virtual ~RegisterHelper() = default;

  RegisterHelper &SetTargetOpName(std::string target_op_name) {
    target_op_name_ = target_op_name;
    return *this;
  }

  RegisterHelper &SetPreCheckFunc(std::function<bool(CNodePtr)> pre_check_func) {
    pre_check_func_ = pre_check_func;
    return *this;
  }

  RegisterHelper &SetNeedCheckSupported(bool need_check_supported) {
    need_check_supported_ = need_check_supported;
    return *this;
  }

  RegisterHelper &SetCheckFunc(std::function<CNodePtr(const CNodePtr &, const CNodePtr &)> check_func) {
    check_func_ = check_func;
    return *this;
  }

  RegisterHelper &SetInputAttrInfo(size_t input_index, std::string attr_name = "", std::string attr_dtype = "") {
    auto find = input_attr_map_.find(input_index);
    if (find != input_attr_map_.end()) {
      MS_LOG(ERROR) << "This input index (" << input_index << ")"
                    << " has been registered.";
      return *this;
    }
    input_attr_map_.insert(std::make_pair(input_index, InputAttrInfo(input_index, attr_name, attr_dtype)));
    return *this;
  }

  std::string GetOpName() const { return op_name_; }
  std::string GetTargetOpName() const { return target_op_name_; }
  std::function<bool(CNodePtr)> GetPreCheckFunc() const { return pre_check_func_; }
  bool GetNeedCheckFlag() const { return need_check_supported_; }
  std::function<CNodePtr(const CNodePtr &, const CNodePtr &)> GetCheckFunc() const { return check_func_; }
  std::map<size_t, InputAttrInfo> GetInputAttrInfoMap() const { return input_attr_map_; }

 private:
  std::string op_name_;
  std::string target_op_name_;
  std::function<bool(CNodePtr)> pre_check_func_{nullptr};
  bool need_check_supported_{false};
  std::function<CNodePtr(const CNodePtr &, const CNodePtr &)> check_func_{nullptr};
  std::map<size_t, InputAttrInfo> input_attr_map_;
};

class BACKEND_EXPORT ConstInputToAttrRegister {
 public:
  static ConstInputToAttrRegister &GetInstance();
  void RegConstToAttrInfo(const std::string &op_name, const std::string &device_name, bool is_dynamic_shape,
                          RegisterHelper *reg_info);
  [[nodiscard]] RegisterHelper *GetConstToAttrInfo(const std::string &op_name, const std::string &device_name,
                                                   bool is_dynamic_shape) const;

 private:
  ConstInputToAttrRegister() = default;
  ~ConstInputToAttrRegister() = default;
  DISABLE_COPY_AND_ASSIGN(ConstInputToAttrRegister)

  static std::string GenerateKey(const std::string &op_name, const std::string &device_name, bool is_dynamic_shape);
  // key: (op_name + device_name + is_dynamic), value: <RegisterHelper>
  std::map<std::string, RegisterHelper *> reg_info_map_;
};

#define REG_CONST_TO_ATTR(op_name, device_name, dynamic)                                           \
  static opt::RegisterHelper g_reg_##device_name##_##dynamic##_##op_name __attribute__((unused)) = \
    opt::RegisterHelper(op_name, device_name, dynamic)

class DeprecatedRegisterHelper {
 public:
  DeprecatedRegisterHelper(const std::string &name, const std::string &device_name, bool is_dynamic_shape, int len,
                           ...);
  ~DeprecatedRegisterHelper() = default;

 private:
  std::shared_ptr<RegisterHelper> reg_info_{nullptr};
};
#define RER_CONST_TO_ATTR_LIST(op_name, backend, dynamic, ...)                  \
  static opt::DeprecatedRegisterHelper g_reg_##backend##_##dynamic##_##op_name( \
    op_name, backend, dynamic, std::tuple_size<decltype(std::make_tuple(__VA_ARGS__))>::value, __VA_ARGS__)
}  // namespace mindspore::opt
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_COMMON_CONST_INPUT_TO_ATTR_FACTORY_H_
