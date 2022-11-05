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
#include "kernel/oplib/super_bar.h"

#include <vector>
#include <fstream>
#include <nlohmann/json.hpp>
#include "include/common/debug/common.h"
namespace mindspore::kernel {
// super bar config
constexpr auto kNodeMap = "NodeMap";
constexpr auto kNodeAttrMap = "NodeAttrMap";
constexpr auto kDynamicShapeNode = "DynamicShapeNode";
constexpr auto kAttrDefaultValue = "AttrDefaultValue";
constexpr auto kNodeName = "NodeName";
constexpr auto kInputOrders = "InputOrders";
constexpr auto kSkipNodes = "SkipNodes";
std::map<std::string, std::string> SuperBar::node_map_ = {};
std::map<std::string, std::string> SuperBar::dynamic_shape_node_map_ = {};
std::map<std::string, std::vector<size_t>> SuperBar::node_input_order_ = {};
std::map<std::string, std::map<std::string, std::string>> SuperBar::node_attr_map_ = {};
std::map<std::string, std::map<std::string, std::string>> SuperBar::node_attr_default_value_map_ = {};
std::vector<std::string> SuperBar::skip_nodes_ = {};

bool SuperBar::LoadSBConfig(const std::string &super_bar_config) {
  auto js = nlohmann::json::parse(super_bar_config);
  if (!LoadSBNodeType(js)) {
    return false;
  }
  if (!LoadSBDynamicShapeNodeType(js)) {
    return false;
  }
  if (!LoadSBNodeAttr(js)) {
    return false;
  }
  if (!LoadSBNodeInput(js)) {
    return false;
  }
  if (!LoadSBNodeAttrDefaultValue(js)) {
    return false;
  }
  if (!LoadSBSkipNodes(js)) {
    return false;
  }
  return true;
}

std::string SuperBar::GetSBNodeType(const std::string &op_name, bool is_dynamic_shape) {
  if (is_dynamic_shape) {
    auto iter = dynamic_shape_node_map_.find(op_name);
    if (iter != dynamic_shape_node_map_.end()) {
      return iter->second;
    }
  }
  auto iter = node_map_.find(op_name);
  return iter == node_map_.end() ? op_name : iter->second;
}

std::string SuperBar::GetSBNodeAttr(const std::string &op_name, const std::string &attr_name) {
  auto iter = node_attr_map_.find(op_name);
  if (iter == node_attr_map_.end()) {
    return attr_name;
  }
  auto iter_attr = iter->second.find(attr_name);
  if (iter_attr == iter->second.end()) {
    return attr_name;
  }
  return iter_attr->second;
}

std::string SuperBar::GetSBNodeAttrDefaultValue(const std::string &op_name, const std::string &attr_name) {
  auto iter = node_attr_default_value_map_.find(op_name);
  if (iter == node_attr_default_value_map_.end()) {
    return "";
  }
  auto iter_attr_value = iter->second.find(attr_name);
  if (iter_attr_value == iter->second.end()) {
    return "";
  }
  return iter_attr_value->second;
}

std::vector<size_t> SuperBar::GetSBNodeInputOrder(const std::string &op_name) {
  auto iter = node_input_order_.find(op_name);
  if (iter == node_input_order_.end()) {
    return {};
  }
  return iter->second;
}

bool SuperBar::IsSkipNode(const std::string &op_name) {
  return std::find(skip_nodes_.begin(), skip_nodes_.end(), op_name) != skip_nodes_.end();
}

bool SuperBar::LoadSBNodeType(const nlohmann::json &js) {
  if (js.find(kNodeMap) == js.end()) {
    MS_LOG(ERROR) << "Find node map failed.";
    return false;
  }
  nlohmann::json node_maps = js.at(kNodeMap);
  for (auto iter = node_maps.begin(); iter != node_maps.end(); ++iter) {
    node_map_.insert({iter.key(), iter->get<std::string>()});
  }
  return true;
}

bool SuperBar::LoadSBDynamicShapeNodeType(const nlohmann::json &js) {
  if (js.find(kDynamicShapeNode) == js.end()) {
    MS_LOG(ERROR) << "Find dynamic shape node map failed.";
    return false;
  }
  nlohmann::json node_maps = js.at(kDynamicShapeNode);
  for (auto iter = node_maps.begin(); iter != node_maps.end(); ++iter) {
    dynamic_shape_node_map_.insert({iter.key(), iter->get<std::string>()});
  }
  return true;
}

bool SuperBar::LoadSBNodeAttr(const nlohmann::json &js) {
  if (js.find(kNodeAttrMap) == js.end()) {
    MS_LOG(ERROR) << "Find node attr map failed.";
    return false;
  }
  nlohmann::json node_attr_maps = js.at(kNodeAttrMap);
  for (auto iter = node_attr_maps.begin(); iter != node_attr_maps.end(); ++iter) {
    const auto &node_type = iter.key();
    auto attrs = iter->get<nlohmann::json>();
    std::map<std::string, std::string> attr_map;
    for (auto iter_attr = attrs.begin(); iter_attr != attrs.end(); ++iter_attr) {
      attr_map.insert({iter_attr.key(), iter_attr->get<std::string>()});
    }
    node_attr_map_[node_type] = attr_map;
  }
  return true;
}

bool SuperBar::LoadSBNodeAttrDefaultValue(const nlohmann::json &js) {
  if (js.find(kAttrDefaultValue) == js.end()) {
    MS_LOG(ERROR) << "Find node attr default value failed.";
    return false;
  }
  nlohmann::json node_attr_maps = js.at(kAttrDefaultValue);
  for (auto iter = node_attr_maps.begin(); iter != node_attr_maps.end(); ++iter) {
    const auto &node_type = iter.key();
    auto attrs = iter->get<nlohmann::json>();
    std::map<std::string, std::string> attr_map;
    for (auto iter_attr = attrs.begin(); iter_attr != attrs.end(); ++iter_attr) {
      attr_map.insert({iter_attr.key(), iter_attr->get<std::string>()});
    }
    node_attr_default_value_map_[node_type] = attr_map;
  }
  return true;
}

bool SuperBar::LoadSBNodeInput(const nlohmann::json &js) {
  if (js.find(kInputOrders) == js.end()) {
    MS_LOG(ERROR) << "Find node input orders key failed, json: " << js.dump();
    return false;
  }
  nlohmann::json node_input_orders = js.at(kInputOrders);
  for (auto iter = node_input_orders.begin(); iter != node_input_orders.end(); ++iter) {
    const auto &node_type = iter.key();
    auto orders = iter->get<std::vector<size_t>>();
    node_input_order_[node_type] = orders;
  }
  return true;
}

bool SuperBar::LoadSBSkipNodes(const nlohmann::json &js) {
  if (js.find(kSkipNodes) == js.end()) {
    MS_LOG(ERROR) << "Find skip node failed, json: " << js.dump();
    return false;
  }
  nlohmann::json skip_nodes = js.at(kSkipNodes);
  if (!skip_nodes.is_array()) {
    MS_LOG(ERROR) << "skip nodes info is error, json: " << skip_nodes.dump();
    return false;
  }
  skip_nodes_ = skip_nodes.get<std::vector<std::string>>();
  return true;
}
}  // namespace mindspore::kernel
