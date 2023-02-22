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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_DICT_TO_PY_EXECUTE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_DICT_TO_PY_EXECUTE_H_

#include <algorithm>
#include <memory>
#include <vector>
#include <string>
#include <map>

#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
namespace irpass {
// DictGetItem --> PyExecute()
class DictGetitemToPyExecute : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto cnode = dyn_cast<CNode>(node);
    MS_EXCEPTION_IF_NULL(cnode);
    // Inputs should be [dict_getitem, dict, item]
    const size_t expect_inputs_size = 3;
    if (cnode->size() != expect_inputs_size) {
      MS_LOG(EXCEPTION) << "DictGetItem should have " << expect_inputs_size << " inputs, but got " << cnode->size();
    }

    const size_t data_index = 1;
    const size_t item_key_index = 2;
    const auto &inputs = cnode->inputs();
    auto &data = inputs[data_index];
    auto &key = inputs[item_key_index];
    MS_EXCEPTION_IF_NULL(data);
    MS_EXCEPTION_IF_NULL(key);

    auto abs_dict = dyn_cast_ptr<abstract::AbstractDictionary>(data->abstract());
    if (abs_dict == nullptr) {
      return nullptr;
    }
    auto func_graph = node->func_graph();
    MS_EXCEPTION_IF_NULL(func_graph);

    // Script
    constexpr auto internal_dict_self_str = "__internal_dict_self__";
    constexpr auto internal_dict_key_str = "__internal_dict_key__";
    std::stringstream script_buffer;
    script_buffer << internal_dict_self_str << "[" << internal_dict_key_str << "]";
    const std::string &script = script_buffer.str();
    const auto script_str = std::make_shared<StringImm>(script);

    // Pack local parameters keys.
    const auto script_dict_self_name = std::make_shared<StringImm>(internal_dict_self_str);
    const auto script_dict_key_name = std::make_shared<StringImm>(internal_dict_key_str);
    std::vector<AnfNodePtr> key_value_names_list{NewValueNode(prim::kPrimMakeTuple)};
    (void)key_value_names_list.emplace_back(NewValueNode(script_dict_self_name));
    (void)key_value_names_list.emplace_back(NewValueNode(script_dict_key_name));
    const auto key_value_name_tuple = func_graph->NewCNode(key_value_names_list);

    // Pack the local parameters values, not support list, tuple, or dict.
    std::vector<AnfNodePtr> key_value_list{NewValueNode(prim::kPrimMakeTuple)};
    (void)key_value_list.emplace_back(data);
    (void)key_value_list.emplace_back(key);
    const auto key_value_tuple = func_graph->NewCNode(key_value_list);

    // Build the new dict node.
    const auto dict_getitem_node = func_graph->NewCNodeInOrder(
      {NewValueNode(prim::kPrimPyExecute), NewValueNode(script_str), key_value_name_tuple, key_value_tuple});
    int64_t index = GetElementIndex(abs_dict->elements(), key);
    const auto &val = abs_dict->elements()[index].second;
    const auto &tensor_val = dyn_cast<abstract::AbstractTensor>(val);
    if (tensor_val != nullptr) {
      const auto &tensor_type = tensor_val->element()->BuildType();
      dict_getitem_node->set_user_data<Type>("__py_execute_tensor_type__", tensor_type);
      const auto &tensor_shape = dyn_cast<abstract::Shape>(tensor_val->BuildShape());
      MS_EXCEPTION_IF_NULL(tensor_shape);
      dict_getitem_node->set_user_data<abstract::Shape>("__py_execute_tensor_shape__", tensor_shape);
      MS_LOG(DEBUG) << "key: " << key->abstract()->BuildValue()->ToString() << ", type: " << tensor_type->ToString()
                    << ", shape: " << tensor_shape->ToString() << ", val: " << tensor_val->ToString();
    }
    MS_LOG(DEBUG) << "Made dict getitem node: " << dict_getitem_node->DebugString();
    dict_getitem_node->set_debug_info(node->debug_info());
    return dict_getitem_node;
  }

 private:
  static int64_t GetElementIndex(const std::vector<abstract::AbstractElementPair> &attrs, const AnfNodePtr &name) {
    auto n_attrs = attrs.size();
    auto name_abstract = dyn_cast_ptr<abstract::AbstractBase>(name->abstract());
    MS_EXCEPTION_IF_NULL(name_abstract);
    auto name_value = name_abstract->BuildValue();
    MS_EXCEPTION_IF_NULL(name_value);
    for (size_t i = 0; i < n_attrs; ++i) {
      if (*name_value == *attrs[i].first->BuildValue()) {
        return SizeToLong(i);
      }
    }
    return SizeToLong(n_attrs);
  }
};

// DictSetItem --> PyExecute()
class DictSetitemToPyExecute : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto cnode = dyn_cast<CNode>(node);
    MS_EXCEPTION_IF_NULL(cnode);
    // Inputs should be [dict_setitem, dict, item, value]
    const size_t expect_inputs_size = 4;
    if (cnode->size() != expect_inputs_size) {
      MS_LOG(EXCEPTION) << "DictSetItem should have " << expect_inputs_size << " inputs, but got " << cnode->size();
    }

    const size_t data_index = 1;
    const size_t item_key_index = 2;
    const size_t item_value_index = 3;
    const auto &inputs = cnode->inputs();
    auto &data = inputs[data_index];
    auto &key = inputs[item_key_index];
    auto &item_value = inputs[item_value_index];
    MS_EXCEPTION_IF_NULL(data);
    MS_EXCEPTION_IF_NULL(key);

    auto abs_dict = dyn_cast_ptr<abstract::AbstractDictionary>(data->abstract());
    if (abs_dict == nullptr) {
      return nullptr;
    }
    auto func_graph = node->func_graph();
    MS_EXCEPTION_IF_NULL(func_graph);

    // Script
    constexpr auto internal_dict_self_str = "__internal_dict_self__";
    constexpr auto internal_dict_key_str = "__internal_dict_key__";
    constexpr auto internal_dict_value_str = "__internal_dict_value__";
    std::stringstream script_buffer;
    script_buffer << "__import__('mindspore').common._utils.dict_setitem(" << internal_dict_self_str << ", "
                  << internal_dict_key_str << ", " << internal_dict_value_str << ")";
    const std::string &script = script_buffer.str();
    const auto script_str = std::make_shared<StringImm>(script);

    // Pack local parameters keys.
    const auto script_dict_self_name = std::make_shared<StringImm>(internal_dict_self_str);
    const auto script_dict_key_name = std::make_shared<StringImm>(internal_dict_key_str);
    const auto script_dict_value_name = std::make_shared<StringImm>(internal_dict_value_str);
    std::vector<AnfNodePtr> key_value_names_list{NewValueNode(prim::kPrimMakeTuple)};
    (void)key_value_names_list.emplace_back(NewValueNode(script_dict_self_name));
    (void)key_value_names_list.emplace_back(NewValueNode(script_dict_key_name));
    (void)key_value_names_list.emplace_back(NewValueNode(script_dict_value_name));
    const auto key_value_name_tuple = func_graph->NewCNode(key_value_names_list);

    // Pack the local parameters values, not support list, tuple, or dict.
    std::vector<AnfNodePtr> key_value_list{NewValueNode(prim::kPrimMakeTuple)};
    (void)key_value_list.emplace_back(data);
    (void)key_value_list.emplace_back(key);
    (void)key_value_list.emplace_back(item_value);
    const auto key_value_tuple = func_graph->NewCNode(key_value_list);

    // Build the new dict node.
    const auto dict_setitem_node = func_graph->NewCNodeInOrder(
      {NewValueNode(prim::kPrimPyExecute), NewValueNode(script_str), key_value_name_tuple, key_value_tuple});
    MS_LOG(DEBUG) << "Made dict setitem node: " << dict_setitem_node->DebugString();
    dict_setitem_node->set_debug_info(node->debug_info());
    return dict_setitem_node;
  }
};

AnfNodePtr ConstructInternalTupleKeysNode(const FuncGraphPtr &fg, const AnfNodePtr &keys_node) {
  constexpr auto internal_tuple_keys_str = "__internal_tuple_keys__";
  MS_EXCEPTION_IF_NULL(fg);
  const auto script_key_tuple_str = std::make_shared<StringImm>(internal_tuple_keys_str);
  auto dict_py_exec_key = std::make_shared<ValueTuple>(std::vector<ValuePtr>{script_key_tuple_str});
  auto dict_tuple_key_value = fg->NewCNode({NewValueNode(prim::kPrimMakeTuple), keys_node});
  const auto make_key_tuple_node = fg->NewCNode({NewValueNode(prim::kPrimPyExecute), NewValueNode(script_key_tuple_str),
                                                 NewValueNode(dict_py_exec_key), dict_tuple_key_value});
  return make_key_tuple_node;
}

AnfNodePtr ConstructInternalTupleValueNode(const FuncGraphPtr &fg, const AnfNodePtr &values_node) {
  constexpr auto internal_tuple_values_str = "__internal_tuple_values__";
  MS_EXCEPTION_IF_NULL(fg);
  const auto script_value_tuple_str = std::make_shared<StringImm>(internal_tuple_values_str);
  auto dict_py_exec_value = std::make_shared<ValueTuple>(std::vector<ValuePtr>{script_value_tuple_str});
  auto dict_tuple_node = fg->NewCNode({NewValueNode(prim::kPrimMakeTuple), values_node});
  const auto make_value_tuple_node =
    fg->NewCNode({NewValueNode(prim::kPrimPyExecute), NewValueNode(script_value_tuple_str),
                  NewValueNode(dict_py_exec_value), dict_tuple_node});
  return make_value_tuple_node;
}

AnfNodePtr ConstructNewDictNode(const FuncGraphPtr &fg, const AnfNodePtr &make_key_tuple_node,
                                const AnfNodePtr &make_value_tuple_node) {
  constexpr auto internal_dict_zip_keys_str = "__internal_dict_zip_keys__";
  constexpr auto internal_dict_zip_values_str = "__internal_dict_zip_values__";
  // Pack the local parameters values
  std::vector<AnfNodePtr> key_value_list{NewValueNode(prim::kPrimMakeTuple)};
  (void)key_value_list.emplace_back(make_key_tuple_node);
  (void)key_value_list.emplace_back(make_value_tuple_node);
  const auto key_value_tuple = fg->NewCNode(key_value_list);

  // Pack local parameters keys.
  const auto script_dict_key_name = std::make_shared<StringImm>(internal_dict_zip_keys_str);
  const auto script_dict_value_name = std::make_shared<StringImm>(internal_dict_zip_values_str);
  std::vector<AnfNodePtr> key_value_names_list{NewValueNode(prim::kPrimMakeTuple)};
  (void)key_value_names_list.emplace_back(NewValueNode(script_dict_key_name));
  (void)key_value_names_list.emplace_back(NewValueNode(script_dict_value_name));
  const auto key_value_name_tuple = fg->NewCNode(key_value_names_list);

  // Construct Script Node
  std::stringstream script_buffer;
  script_buffer << "dict(zip(" << internal_dict_zip_keys_str << "," << internal_dict_zip_values_str << "),)";
  const std::string &script = script_buffer.str();
  const auto script_str = std::make_shared<StringImm>(script);

  // Build the new dict node.
  const auto make_dict_node = fg->NewCNodeInOrder(
    {NewValueNode(prim::kPrimPyExecute), NewValueNode(script_str), key_value_name_tuple, key_value_tuple});
  MS_LOG(DEBUG) << "Made dict node: " << make_dict_node->DebugString();
  return make_dict_node;
}

// MakeDict(keys, values) --> PyExecute('dict(zip(keys, values))', ...)
class MakeDictToPyExecute : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto cnode = dyn_cast<CNode>(node);
    MS_EXCEPTION_IF_NULL(cnode);
    const auto &fg = node->func_graph();
    MS_EXCEPTION_IF_NULL(fg);
    // Local parameters values.
    // Get the key tuple.
    constexpr size_t keys_input_index = 1;
    auto keys_node = cnode->input(keys_input_index);
    const auto make_key_tuple_node = ConstructInternalTupleKeysNode(fg, keys_node);
    make_key_tuple_node->set_debug_info(cnode->input(keys_input_index)->debug_info());
    // Get the value tuple.
    constexpr size_t values_input_index = 2;
    auto values_node = cnode->input(values_input_index);
    const auto make_value_tuple_node = ConstructInternalTupleValueNode(fg, values_node);
    make_value_tuple_node->set_debug_info(cnode->input(values_input_index)->debug_info());

    auto new_dict_node = ConstructNewDictNode(fg, make_key_tuple_node, make_value_tuple_node);
    new_dict_node->set_debug_info(node->debug_info());
    return new_dict_node;
  }
};

// dict(k0:v0, k1:v1, ...) --> PyExecute('dict(zip(keys, values))', ...)
class ValueDictToPyExecute : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) override {
    MS_EXCEPTION_IF_NULL(optimizer);
    auto resource = std::dynamic_pointer_cast<pipeline::Resource>(optimizer->resource());
    MS_EXCEPTION_IF_NULL(resource);
    auto root_fg = resource->func_graph();
    MS_EXCEPTION_IF_NULL(root_fg);
    auto value_node = dyn_cast_ptr<ValueNode>(node);
    MS_EXCEPTION_IF_NULL(value_node);
    auto dict = dyn_cast_ptr<ValueDictionary>(value_node->value());
    MS_EXCEPTION_IF_NULL(dict);
    const auto &keys_values = dict->value();
    std::vector<ValuePtr> key_list;
    key_list.reserve(keys_values.size());
    std::vector<ValuePtr> value_list;
    value_list.reserve(keys_values.size());
    for (const auto &key_value : keys_values) {
      (void)key_list.emplace_back(key_value.first);
      (void)value_list.emplace_back(key_value.second);
    }

    // Local parameters values.
    // Pack the key tuple.
    const auto key_tuple = std::make_shared<ValueTuple>(key_list);

    // Pack the value
    const auto value_tuple = std::make_shared<ValueTuple>(value_list);

    // Generate Make Dict PyExecute Node value
    auto make_key_tuple_node = ConstructInternalTupleKeysNode(root_fg, NewValueNode(key_tuple));
    auto make_value_tuple_node = ConstructInternalTupleValueNode(root_fg, NewValueNode(value_tuple));

    auto make_dict_node = ConstructNewDictNode(root_fg, make_key_tuple_node, make_value_tuple_node);
    make_dict_node->set_debug_info(value_node->debug_info());
    return make_dict_node;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_DICT_TO_PY_EXECUTE_H_
