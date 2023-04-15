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

#include "include/common/fallback.h"

#include <queue>
#include <string>
#include <vector>
#include <algorithm>

#include "include/common/utils/python_adapter.h"
#include "mindspore/core/ops/core_ops.h"
#include "abstract/abstract_value.h"
#include "ir/func_graph.h"
#include "utils/log_adapter.h"

namespace mindspore {
static std::queue<py::object> py_execute_output_queue = std::queue<py::object>();
static std::map<ValuePtr, py::object> py_execute_output_map = std::map<ValuePtr, py::object>();

bool HasPyExecuteOutput() { return !py_execute_output_queue.empty(); }

bool HasPyExecuteOutput(const ValuePtr &key) {
  auto iter = py_execute_output_map.find(key);
  return iter != py_execute_output_map.end();
}

py::object PopPyExecuteOutput() {
  auto output = py_execute_output_queue.front();
  MS_LOG(DEBUG) << "output: " << output;
  py_execute_output_queue.pop();
  return output;
}

void PushPyExecuteOutput(const py::object &output) {
  MS_LOG(DEBUG) << "output: " << output;
  py_execute_output_queue.push(output);
}

void PushPyExecuteOutput(const ValuePtr &key, const py::object &output) {
  auto iter = py_execute_output_map.find(key);
  if (iter != py_execute_output_map.end()) {
    MS_LOG(DEBUG) << "the key:" << key << "of PyExecute result map is already exist. " << key << ":" << iter->second;
    return;
  }
  MS_LOG(DEBUG) << "insert " << key << ":" << output << " in PyExecute map.";
  py_execute_output_map[key] = output;
}

py::object PopPyExecuteOutput(const ValuePtr &key) {
  auto iter = py_execute_output_map.find(key);
  if (iter == py_execute_output_map.end()) {
    MS_LOG(EXCEPTION) << "Cannot find the key(" << key << ") in result map";
  }
  MS_LOG(DEBUG) << "Get " << key << ":" << iter->second << " in PyExecute map.";
  auto output = iter->second;
  MS_LOG(DEBUG) << "output: " << output;
  (void)py_execute_output_map.erase(iter);
  return output;
}

std::vector<std::string> GetPyExecuteInputFromASCIIStr(const std::string &script) {
  // Get substr from script, substr start with kPyExecPrefix and end with kPyExecSuffix.
  std::vector<std::string> ret;
  size_t pos = 0;
  size_t start_pos, end_pos;
  while ((start_pos = script.find(kPyExecPrefix, pos)) != string::npos &&
         (end_pos = script.find(kPyExecSuffix, start_pos + std::strlen(kPyExecPrefix))) != string::npos) {
    auto substr = script.substr(start_pos, end_pos - start_pos + std::strlen(kPyExecSuffix));
    pos = end_pos + std::strlen(kPyExecSuffix);
    ret.push_back(substr);
    MS_LOG(DEBUG) << "Found input: " << substr;
  }
  return ret;
}

AnfNodePtr GeneratePyExecuteNodeWithScriptSrc(const FuncGraphPtr &func_graph, const TypePtrList &types,
                                              const AnfNodePtrList &node_inputs, std::string script_str) {
  // Pack local parameters keys.
  auto inputs_str = GetPyExecuteInputFromASCIIStr(script_str);
  if (inputs_str.size() != node_inputs.size()) {
    if (script_str.find(kPyExecuteSlice) == string::npos) {
      MS_LOG(EXCEPTION) << "Input string size is " << inputs_str.size()
                        << " and input node size is: " << node_inputs.size() << ". Size not match.";
    }
    if (inputs_str.size() == 1 && types.size() > 1 && types[1]->isa<AnyType>()) {
      // The script is subscript, and slice input is PyExecute node.
      auto new_slice_str = ConvertRealStrToASCIIStr("__slice__", 1);
      script_str = inputs_str[0] + "[" + new_slice_str + "]";
      inputs_str = {inputs_str[0], new_slice_str};
    }
  }

  std::vector<AnfNodePtr> key_value_names_list{NewValueNode(prim::kPrimMakeTuple)};
  for (size_t i = 0; i < node_inputs.size(); ++i) {
    if (types[i]->isa<Slice>()) {
      (void)key_value_names_list.emplace_back(NewValueNode("__start__"));
      (void)key_value_names_list.emplace_back(NewValueNode("__stop__"));
      (void)key_value_names_list.emplace_back(NewValueNode("__step__"));
    } else {
      auto input_str = inputs_str[i];
      (void)key_value_names_list.emplace_back(NewValueNode(input_str));
    }
  }
  const auto key_value_name_tuple = func_graph->NewCNode(key_value_names_list);

  // Pack the local parameters values.
  std::vector<AnfNodePtr> key_value_list{NewValueNode(prim::kPrimMakeTuple)};
  for (size_t i = 0; i < node_inputs.size(); ++i) {
    auto input = node_inputs[i];
    if (types[i]->isa<Slice>()) {
      auto start_node = func_graph->NewCNode({NewValueNode(prim::kPrimSliceGetItem), input, NewValueNode("start")});
      auto end_node = func_graph->NewCNode({NewValueNode(prim::kPrimSliceGetItem), input, NewValueNode("stop")});
      auto step_node = func_graph->NewCNode({NewValueNode(prim::kPrimSliceGetItem), input, NewValueNode("step")});
      (void)key_value_list.emplace_back(start_node);
      (void)key_value_list.emplace_back(end_node);
      (void)key_value_list.emplace_back(step_node);
    } else {
      (void)key_value_list.emplace_back(input);
    }
  }
  const auto key_value_tuple = func_graph->NewCNode(key_value_list);

  // Build the PyExecute node.
  auto ret_node = func_graph->NewCNodeInOrder(
    {NewValueNode(prim::kPrimPyExecute), NewValueNode(script_str), key_value_name_tuple, key_value_tuple});
  MS_LOG(DEBUG) << "Generate PyExecute node: " << ret_node;
  return ret_node;
}

void SetNodeExprSrc(const AnfNodePtr &node, const std::string &expr_src) {
  auto node_debug_info = node->debug_info();
  MS_EXCEPTION_IF_NULL(node_debug_info);
  auto node_location = node_debug_info->location();
  MS_EXCEPTION_IF_NULL(node_location);
  node_location->set_expr_src(expr_src);
  MS_LOG(DEBUG) << "Set new expr src '" << expr_src << "' for node: " << node->DebugString();
}

std::string GetNodeExprSrc(const AnfNodePtr &node) {
  auto node_debug_info = node->debug_info();
  MS_EXCEPTION_IF_NULL(node_debug_info);
  auto node_location = node_debug_info->location();
  MS_EXCEPTION_IF_NULL(node_location);
  return node_location->expr_src();
}

bool NeedRemove(char x) {
  return x == ' ' || x == '(' || x == ')';
}

std::string GeneratePyExecuteScriptForBinOrComp(const std::string &left, const std::string &right,
                                                std::string script_str) {
  // trim script_str
  script_str.erase(0, script_str.find_first_not_of(" "));
  script_str.erase(script_str.find_last_not_of(" ") + 1);

  auto real_left = ConvertToRealStr(left);
  auto real_right = ConvertToRealStr(right);
  if (script_str.length() < real_left.length() || script_str.find(real_left) == std::string::npos) {
    MS_LOG(EXCEPTION) << "Left match failed. Script: " << script_str << ", left: " << real_left;
  }
  script_str.erase(script_str.find_first_of(real_left), real_left.size());
  if (script_str.length() < real_right.length() || script_str.find(real_right) == std::string::npos) {
    MS_LOG(EXCEPTION) << "Right match failed. Script: " << script_str << ", right: " << real_right;
  }
  script_str.erase(script_str.find_first_of(real_right), real_right.size());
  script_str.erase(std::remove_if(script_str.begin(), script_str.end(), NeedRemove), script_str.end());
  MS_LOG(DEBUG) << "op str: " << script_str;
  auto ascii_left = ConvertRealStrToASCIIStr(real_left, 0);
  auto ascii_right = ConvertRealStrToASCIIStr(real_right, 1);
  auto ret = ascii_left + script_str + ascii_right;
  return ret;
}

std::string GeneratePyExecuteScriptForUnary(const std::string &operand, std::string script_str) {
  // trim script_str
  script_str.erase(0, script_str.find_first_not_of(" "));
  script_str.erase(script_str.find_last_not_of(" ") + 1);

  auto real_operand = ConvertToRealStr(operand);
  if (script_str.length() < real_operand.length() || script_str.find(real_operand) == std::string::npos) {
    MS_LOG(EXCEPTION) << "UnaryOp match fail. Script str: " << script_str << " and operand str: " << real_operand;
  }
  script_str.erase(script_str.find_first_of(real_operand), real_operand.size());
  script_str.erase(std::remove_if(script_str.begin(), script_str.end(), NeedRemove), script_str.end());
  MS_LOG(DEBUG) << "op str: " << script_str;
  auto ascii_operand = ConvertRealStrToASCIIStr(real_operand, 0);
  auto ret = script_str + " " + ascii_operand;
  return ret;
}

std::string GeneratePyExecuteScriptForSubscript(const std::string &value, const std::string &slice,
                                                std::string script_str, bool is_slice) {
  // trim script_str
  script_str.erase(0, script_str.find_first_not_of(" "));
  script_str.erase(script_str.find_last_not_of(" ") + 1);
  auto real_value = ConvertToRealStr(value);
  auto ascii_value = ConvertRealStrToASCIIStr(real_value, 0);
  std::string ret;
  if (is_slice) {
    ret = ascii_value + kPyExecuteSlice;
  } else {
    auto ascii_slice = ConvertRealStrToASCIIStr(slice, 1);
    ret = ascii_value + "[" + ascii_slice + "]";
  }
  MS_LOG(DEBUG) << "New slice script: " << ret;
  return ret;
}

std::string ConvertRealStrToASCIIStr(const std::string &target, size_t index) {
  std::stringstream script_buffer;
  script_buffer << kPyExecPrefix << std::to_string(index);
  std::vector<size_t> convert_pos;
  for (size_t i = 0; i < target.size(); ++i) {
    auto c = target[i];
    if (!std::isalnum(c)) {
      convert_pos.push_back(i);
    }
  }
  size_t start = 0;
  for (auto end : convert_pos) {
    std::string sub_non_convert = target.substr(start, end - start);
    if (sub_non_convert.size() != 0) {
      script_buffer << kUnderLine << sub_non_convert;
    }
    char sub_convert = target[end];
    std::stringstream hex_s;
    hex_s << kUnderLine << "0x" << std::hex << static_cast<int>(sub_convert);
    script_buffer << hex_s.str();
    start = end + 1;
  }
  if (target.substr(start).size() != 0) {
    script_buffer << kUnderLine << target.substr(start);
  }
  script_buffer << kPyExecSuffix;
  auto ascii_str = script_buffer.str();
  MS_LOG(DEBUG) << "Get ASCII str: " << ascii_str;
  return script_buffer.str();
}

std::string ConvertASCIIStrToRealStr(const std::string &target) {
  size_t sub_target_len = target.size() - std::strlen(kPyExecPrefix) - 3;
  auto sub_target = target.substr(std::strlen(kPyExecPrefix) + 2, sub_target_len);
  std::stringstream script_buffer;
  sub_target = sub_target + "_";
  auto pos = sub_target.find("_");
  while (pos != sub_target.npos) {
    auto cur_str = sub_target.substr(0, pos);
    if (cur_str.size() == 0) {
      break;
    }
    if (cur_str.substr(0, 2) == "0x") {
      script_buffer << char(std::stoi(cur_str, nullptr, 16));
    } else {
      script_buffer << cur_str;
    }
    sub_target = sub_target.substr(pos + 1);
    pos = sub_target.find("_");
  }
  auto real_str = script_buffer.str();
  return real_str;
}

std::string ConvertToRealStr(const std::string &target) {
  if (target.find(kPyExecPrefix) == string::npos) {
    return target;
  }
  std::string real_str = "";
  size_t pos = 0;
  size_t start_pos, end_pos;
  while ((start_pos = target.find(kPyExecPrefix, pos)) != std::string::npos &&
         (end_pos = target.find(kPyExecSuffix, start_pos + std::strlen(kPyExecPrefix))) != std::string::npos) {
    if (start_pos > pos) {
      real_str += target.substr(pos, start_pos - pos);
    }
    auto substr = target.substr(start_pos, end_pos - start_pos + std::strlen(kPyExecSuffix));
    pos = end_pos + std::strlen(kPyExecSuffix);
    real_str += ConvertASCIIStrToRealStr(substr);
  }
  if (pos < target.size()) {
    real_str += target.substr(pos);
  }
  return real_str;
}
}  // namespace mindspore
