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

#include "pipeline/jit/fallback.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>

#include "include/common/utils/python_adapter.h"
#include "utils/log_adapter.h"
#include "ops/core_ops.h"
#include "pipeline/jit/parse/resolve.h"

namespace mindspore {
namespace fallback {
AnfNodePtr ConvertInterpretedObjectToPyExecute(const FuncGraphPtr &fg, const ValuePtr &value, const AnfNodePtr &node) {
  const auto &interpreted_value = dyn_cast<parse::InterpretedObject>(value);
  if (interpreted_value == nullptr) {
    return nullptr;
  }
  const auto &value_node_value = interpreted_value->obj();

  auto value_node_key = interpreted_value->name();
  (void)value_node_key.erase(
    std::remove_if(value_node_key.begin(), value_node_key.end(), [](char c) { return !std::isalnum(c); }),
    value_node_key.end());

  // Set the value node into dict firstly.
  py::module mod = python_adapter::GetPyModule(parse::PYTHON_MOD_PARSE_MODULE);
  constexpr auto set_local_variable = "set_local_variable";
  MS_LOG(DEBUG) << set_local_variable << "(" << value_node_key << ", " << value_node_value << ")";
  (void)python_adapter::CallPyModFn(mod, set_local_variable, value_node_key, value_node_value);

  // Get the value node from the dict in IR.
  std::stringstream script_buffer;
  script_buffer << "__import__('mindspore')._extends.parse.get_local_variable(" << value_node_key << ")";
  const std::string &script = script_buffer.str();
  const auto script_str = std::make_shared<StringImm>(script);

  // Build new CNode for value node.
  ValuePtrList keys({std::make_shared<StringImm>(value_node_key)});
  ValuePtrList values({std::make_shared<StringImm>(value_node_key)});
  const auto interpreted_cnode = fg->NewCNodeInOrder({NewValueNode(prim::kPrimPyExecute), NewValueNode(script_str),
                                                      NewValueNode(std::make_shared<ValueTuple>(keys)),
                                                      NewValueNode(std::make_shared<ValueTuple>(values))});
  constexpr auto debug_recursive_level = 2;
  MS_LOG(DEBUG) << "original node: " << node->DebugString(debug_recursive_level)
                << ", interpreted_cnode: " << interpreted_cnode->DebugString(debug_recursive_level);
  interpreted_cnode->set_debug_info(node->debug_info());
  return interpreted_cnode;
}

// int(x)/float(x)/bool(x) -> PyExecute.
CNodePtr ConvertScalarClassNodeToPyExecute(const std::string &class_name, const CNodePtr &cnode,
                                           const abstract::AnfNodeConfigPtr &conf) {
  static const auto support_fallback_runtime = (common::GetEnv("MS_DEV_ENABLE_FALLBACK_RUNTIME") != "0");
  if (!support_fallback_runtime) {
    return nullptr;
  }
  // Handle int(x), float(x), bool(x), regardless of int(), float(), bool(), int(x, base).
  constexpr size_t required_size = 2;
  constexpr size_t input_index = 1;
  if (cnode->size() != required_size) {
    return nullptr;
  }
  // Obtain eval abstract.
  auto input = cnode->input(input_index);
  auto eng = conf->engine();
  MS_EXCEPTION_IF_NULL(eng);
  auto fg = cnode->func_graph();
  MS_EXCEPTION_IF_NULL(fg);
  auto input_conf = eng->MakeConfig(input, conf->context(), fg);
  MS_EXCEPTION_IF_NULL(input_conf);
  auto input_eval_result = input_conf->ObtainEvalResult();
  MS_EXCEPTION_IF_NULL(input_eval_result);
  const auto &input_abs = input_eval_result->abstract();
  if (input_abs == nullptr) {
    MS_LOG(EXCEPTION) << "No abstract, input_conf: " << input_conf->ToString();
  }
  input->set_abstract(input_abs);
  // Check for match int(x)/float(x)/bool(x).
  std::string scalar_cls;
  TypePtr scalar_type;
  if (class_name == "class 'int'") {
    scalar_cls = "int";
    scalar_type = kInt64;
  } else if (class_name == "class 'float'") {
    scalar_cls = "float";
    scalar_type = kFloat64;
  } else if (class_name == "class 'bool'") {
    scalar_cls = "bool";
    scalar_type = kBool;
    // bool(tuple), bool(list), bool(func) do not need fallback to runtime.
    if (input_abs->isa<abstract::AbstractFunction>()) {
      return nullptr;
    }
    if (input_abs->isa<abstract::AbstractSequence>()) {
      auto abs_seq = input_abs->cast<abstract::AbstractSequencePtr>();
      if (!abs_seq->dynamic_len()) {
        return nullptr;
      }
    }
  } else {
    return nullptr;
  }
  // Check class type. Constant node does not need fallback to runtime.
  bool is_input_constant = !(input_abs->BuildValue()->isa<AnyValue>());
  if (is_input_constant) {
    return nullptr;
  }

  // Create script.
  std::string arg_name = "__internal_" + scalar_cls + "_arg__";
  std::string script = scalar_cls + "(" + arg_name + ")";
  MS_LOG(DEBUG) << "script: " << script;
  auto script_str = std::make_shared<StringImm>(script);
  auto script_node = NewValueNode(script_str);
  script_node->set_abstract(script_str->ToAbstract());
  // Handle local parameter keys.
  auto arg_name_value = std::make_shared<StringImm>(arg_name);
  auto arg_name_node = NewValueNode(arg_name_value);
  arg_name_node->set_abstract(arg_name_value->ToAbstract());
  auto keys_tuple_node = fg->NewCNode({NewValueNode(prim::kPrimMakeTuple), arg_name_node});
  keys_tuple_node->set_abstract(
    std::make_shared<abstract::AbstractTuple>(AbstractBasePtrList{arg_name_node->abstract()}));
  // Handle local parameter values.
  auto values_tuple_node = fg->NewCNode({NewValueNode(prim::kPrimMakeTuple), input});
  values_tuple_node->set_abstract(std::make_shared<abstract::AbstractTuple>(AbstractBasePtrList{input_abs}));
  // Create PyExecute node.
  auto new_node = fg->NewCNode({NewValueNode(prim::kPrimPyExecute), script_node, keys_tuple_node, values_tuple_node});
  new_node->set_abstract(std::make_shared<abstract::AbstractScalar>(kAnyValue, scalar_type));
  new_node->set_user_data<Type>("__py_execute_scalar_type__", scalar_type);
  MS_LOG(ERROR) << "Convert scalar: " << cnode->DebugString() << " -> " << new_node->DebugString();
  return new_node;
}
}  // namespace fallback
}  // namespace mindspore
