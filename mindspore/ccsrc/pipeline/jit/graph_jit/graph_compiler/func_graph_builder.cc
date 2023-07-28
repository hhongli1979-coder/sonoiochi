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

#include "func_graph_builder.h"
#include "ops/framework_ops.h"
#include "ops/sequence_ops.h"
#include "ops/structure_ops.h"
#include "utils.h"
#include "frontend/operator/composite/unpack_call.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/convert_utils_py.h"
#include "pipeline/jit/ps/parse/parse.h"
#include "pipeline/jit/ps/parse/resolve.h"

namespace mindspore {
namespace jit {
namespace graph {

namespace ir {
STATIC_IR_FUNCTOR(IRMutator, vtable).set_dispatch<MindNode>([](const NodePtr &node, IRMutator *m) { return node; });
}  // namespace ir

FuncGraphPtr FuncGraphBuilder::BuildFuncGraph(const ir::FunctionNodePtr &func, const py::tuple &args,
                                              const py::dict &kwargs) {
  FuncGraphBuilderPtr builder = std::make_shared<FuncGraphBuilder>(func);
  return builder->Build(args, kwargs);
}

FuncGraphPtr FuncGraphBuilder::Build(const py::tuple &args, const py::dict &kwargs) {
  func_graph_->debug_info()->set_name(func_->GetName());
  if (func_graph_->manager() == nullptr) {
    if (func_graph_mgr_ == nullptr) {
      func_graph_mgr_ = Manage(func_graph_, true);
    } else {
      func_graph_mgr_->AddFuncGraph(func_graph_);
    }
  }
  args_ = args;
  kwargs_ = kwargs;
  enable_tuple_broaden_ = func_->GetAttr("enable_tuple_broaden");
  auto nodes = Mutate(func_);
  parse::Parser::UpdateTopFuncGraph(func_graph_);
  return func_graph_;
}

#define DEFINE_UN_NODE_MUTATE_(OP)                                                                 \
  ir::NodePtr FuncGraphBuilder::Mutate_(const OP &node) {                                          \
    auto arg = Mutate(node->GetArg());                                                             \
    MS_EXCEPTION_IF_CHECK_FAIL(arg->GetKind() == ir::kKindIntrinsic, "Excepted arg as MindNode."); \
    auto op = GraphUtils::GetPrimOrMetaFuncGraph(node->GetOpCode());                               \
    auto anf = arg->cast<MindNodePtr>()->GetNode();                                                \
    auto n = func_graph_->NewCNodeInOrder({op, anf});                                              \
    return std::make_shared<MindNode>(n);                                                          \
  }

DEFINE_UN_NODE_MUTATE_(ir::NegativeNodePtr)
DEFINE_UN_NODE_MUTATE_(ir::NotNodePtr)
DEFINE_UN_NODE_MUTATE_(ir::InvertNodePtr)
DEFINE_UN_NODE_MUTATE_(ir::CastNodePtr)

#define DEFINE_BIN_NODE_MUTATE_(OP)                                           \
  ir::NodePtr FuncGraphBuilder::Mutate_(const OP &node) {                     \
    auto op = GraphUtils::GetPrimOrMetaFuncGraph(node->GetOpCode());          \
    auto left = Mutate(node->GetLeftArg())->cast<MindNodePtr>()->GetNode();   \
    auto right = Mutate(node->GetRightArg())->cast<MindNodePtr>()->GetNode(); \
    CNodePtr n = func_graph_->NewCNodeInOrder({op, left, right});             \
    return std::make_shared<MindNode>(n);                                     \
  }

DEFINE_BIN_NODE_MUTATE_(ir::AddNodePtr)
DEFINE_BIN_NODE_MUTATE_(ir::SubNodePtr)
DEFINE_BIN_NODE_MUTATE_(ir::MulNodePtr)
DEFINE_BIN_NODE_MUTATE_(ir::DivNodePtr)
DEFINE_BIN_NODE_MUTATE_(ir::BitwiseNodePtr)
DEFINE_BIN_NODE_MUTATE_(ir::BinaryOperationPtr)

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::ParameterPtr &node) {
  auto param = std::make_shared<Parameter>(func_graph_);
  MS_EXCEPTION_IF_NULL(param);
  std::string name = node->GetName();
  param->set_name(name);
  MS_EXCEPTION_IF_NULL(param->debug_info());
  param->debug_info()->set_name(name);
  auto category = node->GetCategory();
  // kwargs
  py::object object;
  if (category == 3) {
    object = kwargs_;
  } else {
    MS_EXCEPTION_IF_CHECK_FAIL(node->GetIndex() < args_.size(), "Parameter " + name + " has no arguments");
    object = args_[node->GetIndex()];
  }
  AnfNodePtr value = GraphUtils::ConvertPythonObjectToAnfNode(object);
  param->set_abstract(GraphUtils::ArgsToAbstract(object, GetValueNode<ValuePtr>(value), enable_tuple_broaden_));
  auto defalut_value = node->GetDefaultValue();
  if (defalut_value != nullptr) {
    AnfNodePtr value_node = Mutate(defalut_value)->cast<MindNodePtr>()->GetNode();
    func_graph_->set_param_default_value(name, value_node);
  }
  return std::make_shared<MindNode>(param);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::FunctionNodePtr &node) {
  func_graph_->set_has_vararg(node->HasVarArg());
  func_graph_->set_kwonlyargs_count(node->GetKwOnlyArgsCnt());
  func_graph_->set_has_kwarg(node->HasKwArg());
  bool drop_param = node->GetAttr("is_method");
  for (auto &parameter : node->GetParameters()) {
    parameter = Mutate(parameter);
    MS_EXCEPTION_IF_CHECK_FAIL(parameter->GetKind() == ir::kKindIntrinsic, "Not Excepted value of parameter.");
    auto param = parameter->cast<MindNodePtr>()->GetNode()->cast<ParameterPtr>();
    if (!drop_param) {
      func_graph_->add_parameter(param);
    }
    drop_param = false;
    assigned_vars_.emplace(param->name(), param);
  }
  auto nodes = node->GetNodes();
  for (auto iter = nodes.begin(); iter != nodes.end();) {
    auto new_node = Mutate(*iter);
    if (new_node == nullptr) {
      iter = nodes.erase(iter);
    } else {
      *iter = new_node;
      iter++;
    }
  }
  return node;
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::ValuePtr &node) {
  auto value = GraphUtils::ConvertPythonObjectToAnfNode(node->GetValue());
  return std::make_shared<MindNode>(value);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::ReturnNodePtr &node) {
  auto arg = Mutate(node->GetArg());
  MS_EXCEPTION_IF_CHECK_FAIL(arg->GetKind() == ir::kKindIntrinsic, "Not Excepted arg of return.");
  CNodePtr n = func_graph_->NewCNodeInOrder({NewValueNode(prim::kPrimReturn), arg->cast<MindNodePtr>()->GetNode()});
  func_graph_->set_return(n);
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::FormatNodePtr &node) {
  auto arg = node->GetArg(0);
  MS_EXCEPTION_IF_CHECK_FAIL(arg->isa<ir::Value>(), "The arg of format must be object.");
  py::object top = arg->cast<ir::ValuePtr>()->GetValue();
  py::object format;
  auto fmt_flag = node->GetFormatType();
  switch (fmt_flag & 0x03) {
    case 0x00: {
      break;
    }
    case 0x01: {
      top = py::reinterpret_steal<py::object>(PyObject_Str(top.ptr()));
      break;
    }
    case 0x02: {
      top = py::reinterpret_steal<py::object>(PyObject_Repr(top.ptr()));
      break;
    }
    case 0x03: {
      top = py::reinterpret_steal<py::object>(PyObject_ASCII(top.ptr()));
      break;
    }
    default: {
      if ((fmt_flag & 0x04) == 0x04) {
        arg = node->GetArg(1);
        MS_EXCEPTION_IF_CHECK_FAIL(arg->isa<ir::Value>(), "The fmt must be object.");
        format = arg->cast<ir::ValuePtr>()->GetValue();
      }
      break;
    }
  }
  py::str obj = py::cast<py::str>(PyObject_Format(top.ptr(), format.ptr()));
  AnfNodePtr value = GraphUtils::ConvertPythonObjectToAnfNode(obj);
  return std::make_shared<MindNode>(value);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::IsNodePtr &node) {
  auto left = Mutate(node->GetLeftArg())->cast<MindNodePtr>()->GetNode();
  auto right = Mutate(node->GetRightArg())->cast<MindNodePtr>()->GetNode();
  PrimitivePtr prim = node->IsInvert() ? prim::kPrimIsNot : prim::kPrimIs_;
  AnfNodePtr n = func_graph_->NewCNodeInOrder(prim, {left, right});
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::ContainsNodePtr &node) {
  auto left = Mutate(node->GetLeftArg())->cast<MindNodePtr>()->GetNode();
  auto right = Mutate(node->GetRightArg())->cast<MindNodePtr>()->GetNode();
  auto name = node->IsInvert() ? "not_in_" : "in_";
  CNodePtr n = func_graph_->NewCNodeInOrder({GraphUtils::GetMetaFuncGraph(name), left, right});
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::StoreNodePtr &node) {
  auto left = Mutate(node->GetLeftArg())->cast<MindNodePtr>()->GetNode();
  auto right = Mutate(node->GetRightArg())->cast<MindNodePtr>()->GetNode();
  MS_EXCEPTION_IF_CHECK_FAIL(IsValueNode<StringImm>(right), "Excepted var name.");
  assigned_vars_[GetValue<std::string>(GetValueNode(right))] = left;
  return nullptr;
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::CompareNodePtr &node) {
  std::vector<std::string> ops = {"less", "less_equal", "equal", "not_equal", "greater", "greater_equal"};
  auto left = Mutate(node->GetLeftArg())->cast<MindNodePtr>()->GetNode();
  auto right = Mutate(node->GetRightArg())->cast<MindNodePtr>()->GetNode();
  CNodePtr n = func_graph_->NewCNodeInOrder({GraphUtils::GetMetaFuncGraph(ops[node->GetInstrArg()]), left, right});
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::UpdateNodePtr &node) {
  auto left = Mutate(node->GetLeftArg())->cast<MindNodePtr>()->GetNode();
  auto right = Mutate(node->GetRightArg())->cast<MindNodePtr>()->GetNode();
  AnfNodePtrList array = {left, right};
  CNodePtr n = nullptr;
  if (node->GetOpCode() == LIST_EXTEND) {
    n = MergeList(array);
  } else {
    n = MergeDict(array);
  }
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::LoadNodePtr &node) {
  AnfNodePtr n = Mutate(node->GetArg(0))->cast<MindNodePtr>()->GetNode();
  ir::OpCode op_code = node->GetOpCode();
  if (op_code == LOAD_CONST) {
    // no need to do anything
  } else if (op_code == LOAD_FAST) {
    MS_EXCEPTION_IF_CHECK_FAIL(IsValueNode<StringImm>(n), "Invalid var name.");
    std::string key = GetValue<std::string>(GetValueNode(n));
    auto found = assigned_vars_.find(key);
    MS_EXCEPTION_IF_CHECK_FAIL(found != assigned_vars_.end(), "Found not define var " + key + ".");
    n = assigned_vars_[key];
  } else if (op_code == LOAD_GLOBAL || op_code == LOAD_CLOSURE) {
    n = Mutate(node->GetArg(1))->cast<MindNodePtr>()->GetNode();
  } else {
    auto base = Mutate(node->GetArg(1))->cast<MindNodePtr>()->GetNode();
    auto attr = Mutate(node->GetArg(0))->cast<MindNodePtr>()->GetNode();
    MS_EXCEPTION_IF_CHECK_FAIL(IsValueNode<StringImm>(attr), "Excepted attr/name.");
    n = func_graph_->NewCNodeInOrder(prim::kPrimGetAttr, {base, attr});
  }
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::BuildNodePtr &node) {
  AnfNodePtrList array;
  for (const auto &arg : node->GetArgs()) {
    array.push_back(Mutate(arg)->cast<MindNodePtr>()->GetNode());
  }
  auto prim = GraphUtils::GetPrimitive(node->GetOpCode());
  if (prim == prim::kPrimStringConcat) {
    while (array.size() > 2) {
      size_t array_new_size = array.size() - 2;
      CNodePtr string_concat =
        func_graph_->NewCNodeInOrder(prim::kPrimStringConcat, {array.back(), array[array_new_size]});
      array.resize(array_new_size);
      array.push_back(string_concat);
    }
  }
  if (prim == prim::kPrimMakeSlice) {
    while (array.size() < 3) {
      array.push_back(NewValueNode(kNone));
    }
  }
  if (prim == prim::kPrimMakeDict) {
    AnfNodePtrList keys;
    AnfNodePtrList values;
    if (node->GetOpCode() == BUILD_MAP) {
      for (size_t index = 0; index < array.size(); index += 2) {
        values.push_back(array[index]);
        keys.push_back(array[index + 1]);
      }
    } else {
      AnfNodePtr const_key = array.back();
      array.pop_back();
      auto tuple = GetValueNode<ValueTuplePtr>(const_key);
      MS_EXCEPTION_IF_CHECK_FAIL((tuple->size() == array.size()), "The count of keys not match the size of Dict.");
      for (auto value : tuple->value()) {
        keys.push_back(NewValueNode(value));
      }
      values.insert(values.begin(), array.begin(), array.end());
    }
    CNodePtr cnode_keys = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, keys);
    CNodePtr cnode_values = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, values);
    array.clear();
    array.push_back(cnode_keys);
    array.push_back(cnode_values);
  }
  CNodePtr n = func_graph_->NewCNodeInOrder(prim, array);
  return std::make_shared<MindNode>(n);
}

ir::NodePtr FuncGraphBuilder::Mutate_(const ir::CallNodePtr &node) {
  AnfNodePtrList nodes;
  if (node->GetOpCode() == CALL_FUNCTION_KW) {
    nodes.push_back(NewValueNode(std::make_shared<prim::UnpackCall>("unpack_call")));
  }
  for (const auto &arg : node->GetArgs()) {
    nodes.push_back(Mutate(arg)->cast<MindNodePtr>()->GetNode());
  }
  if (node->GetOpCode() == CALL_FUNCTION_KW) {
    MS_EXCEPTION_IF_CHECK_FAIL(IsValueNode<ValueTuple>(nodes.back()), "Expected tuple node.");
    auto keys_tuple = GetValueNode<ValueTuplePtr>(nodes.back());
    nodes.pop_back();
    AnfNodePtrList keys;
    for (const auto &key : keys_tuple->value()) {
      keys.push_back(NewValueNode(key));
    }
    CNodePtr keys_cnode = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, std::move(keys));
    size_t args_cnt = nodes.size() - keys_tuple->size();
    AnfNodePtrList values(nodes.begin() + args_cnt, nodes.end());
    nodes.resize(args_cnt);
    if (args_cnt > 2) {
      AnfNodePtrList pos_args(nodes.begin() + 2, nodes.end());
      nodes.resize(2);
      CNodePtr pos_args_cnode = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, std::move(pos_args));
      nodes.push_back(pos_args_cnode);
    }
    CNodePtr values_cnode = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, std::move(values));
    CNodePtr kwargs_node = func_graph_->NewCNodeInOrder(prim::kPrimMakeDict, {keys_cnode, values_cnode});
    nodes.push_back(kwargs_node);
  }
  return std::make_shared<MindNode>(func_graph_->NewCNodeInOrder(std::move(nodes)));
}

CNodePtr FuncGraphBuilder::MergeList(const AnfNodePtrList &elements) {
  MS_EXCEPTION_IF_CHECK_FAIL(IsValueNode<ValueTuple>(elements.back()), "Invalid args of list extend.");
  AnfNodePtrList list;
  for (size_t index = 0; index < elements.size() - 1; index++) {
    MS_EXCEPTION_IF_CHECK_FAIL(IsPrimitiveCNode(elements[index], prim::kPrimMakeList),
                               "Invalid args of list extend target.");
    auto inputs = elements[index]->cast<CNodePtr>()->inputs();
    list.insert(list.end(), inputs.begin() + 1, inputs.end());
  }
  auto valueTuple = GetValuePtr<ValueTuple>(elements.back());
  for (auto e : valueTuple->value()) {
    list.push_back(NewValueNode(e));
  }
  return func_graph_->NewCNodeInOrder(prim::kPrimMakeList, list);
}

CNodePtr FuncGraphBuilder::ConvertValueDictionaryToCNode(const AnfNodePtr &node) {
  bool is_make_dict_node = IsPrimitiveCNode(node, prim::kPrimMakeDict);
  bool is_param = node->isa<Parameter>();
  MS_EXCEPTION_IF_CHECK_FAIL((is_make_dict_node || is_param || IsValueNode<ValueDictionary>(node)),
                             "Can't convert non-dictionary to dict node.");
  if (is_make_dict_node) {
    return node->cast<CNodePtr>();
  }
  if (is_param) {
    auto value = node->abstract()->BuildValue();
    return ConvertValueDictionaryToCNode(NewValueNode(value));
  }
  auto dict = GetValueNode<ValueDictionaryPtr>(node);
  AnfNodePtrList keys;
  keys.push_back(NewValueNode(prim::kPrimMakeTuple));
  AnfNodePtrList values;
  values.push_back(NewValueNode(prim::kPrimMakeTuple));
  for (auto &[key, value] : dict->value()) {
    keys.push_back(NewValueNode(key));
    values.push_back(NewValueNode(value));
  }
  CNodePtr keys_cnode = func_graph_->NewCNodeInOrder(std::move(keys));
  CNodePtr values_cnode = func_graph_->NewCNodeInOrder(std::move(values));
  return func_graph_->NewCNodeInOrder({NewValueNode(prim::kPrimMakeDict), keys_cnode, values_cnode});
}

CNodePtr FuncGraphBuilder::MergeDict(AnfNodePtrList &elements) {
  for (auto &element : elements) {
    element = ConvertValueDictionaryToCNode(element);
  }
  AnfNodePtrList keys;
  AnfNodePtrList values;
  for (const auto &element : elements) {
    auto element_keys = element->cast<CNodePtr>()->input(1)->cast<CNodePtr>()->inputs();
    keys.insert(keys.end(), element_keys.begin() + 1, element_keys.end());
    auto element_values = element->cast<CNodePtr>()->input(2)->cast<CNodePtr>()->inputs();
    values.insert(values.end(), element_values.begin() + 1, element_values.end());
  }
  CNodePtr keys_cnode = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, keys);
  CNodePtr values_cnode = func_graph_->NewCNodeInOrder(prim::kPrimMakeTuple, values);
  return func_graph_->NewCNodeInOrder({NewValueNode(prim::kPrimMakeDict), keys_cnode, values_cnode});
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore
