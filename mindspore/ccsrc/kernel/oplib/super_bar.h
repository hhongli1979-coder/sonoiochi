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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_OPLIB_SUPER_BAR_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_OPLIB_SUPER_BAR_
#include <map>
#include <vector>
#include <string>
#include <nlohmann/json.hpp>
namespace mindspore::kernel {
class SuperBar {
 public:
  SuperBar() = default;
  ~SuperBar() = default;
  static bool LoadSBConfig(const std::string &super_bar_config);
  static std::string GetSBNodeType(const std::string &op_name, bool is_dynamic_shape = false);
  static std::string GetSBNodeAttr(const std::string &op_name, const std::string &attr_name);
  static std::string GetSBNodeAttrDefaultValue(const std::string &op_name, const std::string &attr_name);
  static std::vector<size_t> GetSBNodeInputOrder(const std::string &op_name);
  static bool IsSkipNode(const std::string &op_name);

 private:
  static bool LoadSBNodeType(const nlohmann::json &js);
  static bool LoadSBDynamicShapeNodeType(const nlohmann::json &js);
  static bool LoadSBNodeAttr(const nlohmann::json &js);
  static bool LoadSBNodeAttrDefaultValue(const nlohmann::json &js);
  static bool LoadSBNodeInput(const nlohmann::json &js);
  static bool LoadSBSkipNodes(const nlohmann::json &js);
  static std::map<std::string, std::string> node_map_;
  static std::map<std::string, std::string> dynamic_shape_node_map_;
  static std::map<std::string, std::vector<size_t>> node_input_order_;
  static std::map<std::string, std::map<std::string, std::string>> node_attr_map_;
  static std::map<std::string, std::map<std::string, std::string>> node_attr_default_value_map_;
  static std::vector<std::string> skip_nodes_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_OPLIB_SUPER_BAR_
