/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_OPLIB_OPLIB_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_OPLIB_OPLIB_H_
#include <vector>
#include <string>
#include <memory>
#include <map>
#include <nlohmann/json.hpp>
#include "utils/ms_utils.h"
#include "backend/kernel_compiler/oplib/opinfo.h"

namespace mindspore {
namespace kernel {
class OpLib {
 public:
  OpLib() = default;
  virtual ~OpLib() = default;
  static bool RegOp(const std::string &json_string, const std::string &impl_path);
  static std::shared_ptr<OpInfo> FindOp(const std::string &op_name, OpImplyType imply_type,
                                        bool is_dynamic_shape = false);
  static bool RegTbeOp(const std::string &soc_version);

 protected:
  static std::multimap<std::string, std::shared_ptr<OpInfo>> op_info_;

 private:
  static bool RegOpFromLocalInfo();
  static bool DecodeOpInfo(const nlohmann::json &obj, OpImplyType imply_type, const std::string &impl_path);
  static bool DecodeAttr(const nlohmann::json &obj, OpImplyType imply_type, const std::shared_ptr<OpInfo> &op_info);
  static bool DecodeDtypeFormat(const nlohmann::json &dtype_format, const std::shared_ptr<OpIOInfo> &op_io,
                                size_t index);
  static void DecodeTBESpecificInfo(const nlohmann::json &obj, const std::shared_ptr<OpInfo> &op_info);
  static void DecodeAKGSpecificInfo(const nlohmann::json &obj, const std::shared_ptr<OpInfo> &op_info);
  static bool DecodeInputOutput(const nlohmann::json &obj, OpImplyType imply_type, OpIOType io_type,
                                const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &dtype_format);
  static bool GetRefInfo(const std::shared_ptr<OpInfo> &op_info);
  static bool CheckRepetition(const std::shared_ptr<OpInfo> &op_info);
  static bool SetTBEOp(nlohmann::json op_json);
  static void SetTBESpecificInfo(const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &op_value,
                                 const std::string &op_name);
  static bool SetTBEAttr(const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &op_value);
  static bool SetTBEInputOutput(const std::shared_ptr<OpInfo> &op_info, const nlohmann::json &op_value,
                                OpIOType io_type, const std::vector<std::string> &io_list);
  static void SplitString(const std::string &str, const std::shared_ptr<std::vector<std::string>> &str_list_ptr,
                          const char *split_string, const char *str_prefix);
  static void InputOrderAdjust(const std::string &op_name,
                               const std::shared_ptr<std::vector<std::string>> &input_list_ptr);
  static void GetInputOutputList(const nlohmann::json &op_value,
                                 const std::shared_ptr<std::vector<std::string>> &io_list_ptr, const char *json_key);
  static void FilterUselessDtype(const std::shared_ptr<std::vector<std::string>> &dtype_ptr,
                                 const std::shared_ptr<std::vector<std::string>> &format_ptr);
  static void FormatNameAdjust(const std::shared_ptr<std::vector<std::string>> &format_ptr);
  static std::string GetOpInfo(const nlohmann::json &op, const std::string &key, const char *default_value);
  static void SetTBEAttrSingle(const std::string &attr_name, const nlohmann::json &attr_map,
                               const std::shared_ptr<OpAttr> &op_attr);
  static void SetTBEAttrDefaultValue(const std::string &op_name, const std::shared_ptr<OpAttr> &op_attr,
                                     const std::string &attr_name);
  template <typename T>
  static void SetValue(const nlohmann::json &obj, const char *key_value, const std::shared_ptr<T> &op_io,
                       void (T::*set_value)(const std::string &));
};

template <typename T>
inline void OpLib::SetValue(const nlohmann::json &obj, const char *key_value, const std::shared_ptr<T> &op_io,
                            void (T::*set_value)(const std::string &)) {
  if (obj.find(key_value) != obj.end()) {
    ((*op_io).*set_value)(obj.at(key_value));
  }
}

}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_OPLIB_OPLIB_H_
