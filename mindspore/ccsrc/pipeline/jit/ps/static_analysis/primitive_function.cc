/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/ps/static_analysis/primitive_function.h"

#include <string>
#include "abstract/abstract_value.h"
#include "frontend/operator/ops.h"
#include "frontend/operator/composite/do_signature.h"
#include "pipeline/jit/ps/fallback.h"
#include "pipeline/jit/ps/parse/resolve.h"
#include "pipeline/jit/ps/parse/parse_base.h"
#include "pipeline/jit/ps/parse/data_converter.h"
#include "pipeline/jit/ps/static_analysis/prim.h"
#include "mindspore/ops/op_def/structure_ops.h"

namespace mindspore {
namespace prim {
namespace {
py::dict GetOpLabelsDict() {
  py::module mod = py::module::import(parse::PYTHON_MOD_PRIMITIVE_OP_CREATE_INSTANCE_HELPER_MODULE);
  if (!py::hasattr(mod, parse::PYTHON_MOD_PRIMITIVE_OP_LABELS_DICT)) {
    MS_LOG(INTERNAL_EXCEPTION) << "Can not found " << parse::PYTHON_MOD_PRIMITIVE_OP_LABELS_DICT << " in "
                               << parse::PYTHON_MOD_PRIMITIVE_OP_CREATE_INSTANCE_HELPER_MODULE << ".";
  }
  return mod.attr(parse::PYTHON_MOD_PRIMITIVE_OP_LABELS_DICT);
}

py::dict GetOpDefaultDict() {
  py::module mod = py::module::import(parse::PYTHON_MOD_PRIMITIVE_OP_CREATE_INSTANCE_HELPER_MODULE);
  if (!py::hasattr(mod, parse::PYTHON_MOD_PRIMITIVE_OP_DEFAULT_VALUE_DICT)) {
    MS_LOG(INTERNAL_EXCEPTION) << "Can not found " << parse::PYTHON_MOD_PRIMITIVE_OP_DEFAULT_VALUE_DICT << "in "
                               << parse::PYTHON_MOD_PRIMITIVE_OP_CREATE_INSTANCE_HELPER_MODULE << ".";
  }
  return mod.attr(parse::PYTHON_MOD_PRIMITIVE_OP_DEFAULT_VALUE_DICT);
}

AnfNodePtr ConvertWeakNode(const AnfNodeWeakPtr &weak_node) {
  const auto &node = weak_node.lock();
  MS_EXCEPTION_IF_NULL(node);
  return node;
}

std::string BuildArgsListInfo(const AnfNodePtrList &args_list) {
  std::stringstream info_ss;
  info_ss << "{";
  constexpr int recursive_level = 3;
  for (size_t i = 0; i < args_list.size(); ++i) {
    info_ss << "[" << i << "]: ";
    if (i == args_list.size() - 1) {
      info_ss << args_list[i]->DebugString(recursive_level);
    } else {
      info_ss << args_list[i]->DebugString(recursive_level) << ", ";
    }
  }
  info_ss << "}";
  return info_ss.str();
}

std::string BuildErrorMsgForDefaultArgs(const std::string &prim_name, size_t required_size, size_t actual_size,
                                        bool check_init) {
  std::stringstream ss;
  std::string args_type_str = check_init ? "init arguments" : "inputs";
  ss << "For operator[" << prim_name << "], the number of " << args_type_str
     << " (including default arguments) should be " << required_size
     << ", but the actual number of inputs is not satisfied, which is " << actual_size << ".";
  return ss.str();
}

std::string BuilidArgsTypeString(const abstract::AbstractBasePtr &arg_abs) {
  auto arg_type = arg_abs->BuildType();
  MS_EXCEPTION_IF_NULL(arg_type);
  if (arg_type->isa<Bool>()) {
    return "bool";
  }
  if (arg_type->isa<Int>() || arg_type->isa<UInt>()) {
    return "int";
  }
  if (arg_type->isa<Float>() || arg_type->isa<BFloat>()) {
    return "float";
  }
  if (arg_type->isa<String>()) {
    return "string";
  }
  if (arg_type->isa<TypeNone>()) {
    return "None";
  }
  if (arg_type->isa<TensorType>()) {
    return "Tensor";
  }
  if (arg_type->isa<Tuple>() || arg_type->isa<List>()) {
    auto seq_abs = arg_abs->cast_ptr<abstract::AbstractSequence>();
    MS_EXCEPTION_IF_NULL(seq_abs);
    std::string seq_type = arg_type->isa<Tuple>() ? "tuple" : "list";
    if (seq_abs->dynamic_len()) {
      return seq_type;
    }
    std::stringstream ss;
    ss << seq_type << "<";
    for (size_t i = 0; i < seq_abs->size(); i++) {
      if (i == 0) {
        ss << BuilidArgsTypeString(seq_abs->elements()[i]);
      } else {
        ss << ", " << BuilidArgsTypeString(seq_abs->elements()[i]);
      }
    }
    ss << ">";
    return ss.str();
  }
  return arg_type->ToString();
}

bool IsGetAttrNode(const AnfNodePtr &op_node) {
  if (IsPrimitiveCNode(op_node, prim::kPrimGetAttr) ||
      IsPrimitiveCNodeWithoutDoSignature(op_node, prim::kPrimGetAttr)) {
    return true;
  }
  if (op_node->isa<CNode>()) {
    constexpr size_t index_op = 0;
    auto inner_op_node = op_node->cast<CNodePtr>()->input(index_op);
    if (IsPrimitiveCNode(inner_op_node, prim::kPrimResolve)) {
      constexpr size_t index_symbol = 2;
      auto symbol_node = GetValueNode<parse::SymbolPtr>(inner_op_node->cast<CNodePtr>()->input(index_symbol));
      return symbol_node != nullptr && symbol_node->symbol() == "getattr";
    }
  }
  return false;
}

template <typename T>
bool ValidateSequenceType(const abstract::AbstractBasePtr &abs_seq, ops::OP_DTYPE type_elem) {
  if (!abs_seq->isa<T>()) {
    return false;
  }
  if (type_elem == ops::OP_DTYPE::DT_ANY) {
    return true;
  }
  auto abs = abs_seq->cast<abstract::AbstractSequencePtr>();
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->dynamic_len()) {
    return true;
  }
  return std::all_of(abs->elements().cbegin(), abs->elements().cend(),
                     [&type_elem](const auto &abs_elem) { return ValidateArgsType(abs_elem, type_elem); });
}

bool ValidateArgsSequenceType(const AbstractBasePtr &abs_arg, ops::OP_DTYPE type_arg) {
  switch (static_cast<int>(type_arg)) {
    case ops::OP_DTYPE::DT_TUPLE_BOOL: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_BOOL);
    }
    case ops::OP_DTYPE::DT_TUPLE_INT: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_INT);
    }
    case ops::OP_DTYPE::DT_TUPLE_FLOAT: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_FLOAT);
    }
    case ops::OP_DTYPE::DT_TUPLE_NUMBER: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_NUMBER);
    }
    case ops::OP_DTYPE::DT_TUPLE_TENSOR: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_TENSOR);
    }
    case ops::OP_DTYPE::DT_TUPLE_STR: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_STR);
    }
    case ops::OP_DTYPE::DT_TUPLE_ANY: {
      return ValidateSequenceType<abstract::AbstractTuple>(abs_arg, ops::OP_DTYPE::DT_ANY);
    }
    case ops::OP_DTYPE::DT_LIST_BOOL: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_BOOL);
    }
    case ops::OP_DTYPE::DT_LIST_INT: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_INT);
    }
    case ops::OP_DTYPE::DT_LIST_FLOAT: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_FLOAT);
    }
    case ops::OP_DTYPE::DT_LIST_NUMBER: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_NUMBER);
    }
    case ops::OP_DTYPE::DT_LIST_TENSOR: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_TENSOR);
    }
    case ops::OP_DTYPE::DT_LIST_STR: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_STR);
    }
    case ops::OP_DTYPE::DT_LIST_ANY: {
      return ValidateSequenceType<abstract::AbstractList>(abs_arg, ops::OP_DTYPE::DT_ANY);
    }
    default: {
      MS_EXCEPTION(ValueError) << "Unknown op dtype " << ops::OpDtypeToString(type_arg);
    }
  }
}
}  // namespace

bool ValidateArgsType(const abstract::AbstractBasePtr &abs_arg, ops::OP_DTYPE type_arg) {
  auto abs_type = abs_arg->BuildType();
  MS_EXCEPTION_IF_NULL(abs_type);
  switch (static_cast<int>(type_arg)) {
    case ops::OP_DTYPE::DT_ANY: {
      return true;
    }
    case ops::OP_DTYPE::DT_BOOL: {
      return abs_arg->isa<abstract::AbstractScalar>() && abs_type->isa<Bool>();
    }
    case ops::OP_DTYPE::DT_INT: {
      return abs_arg->isa<abstract::AbstractScalar>() && (abs_type->isa<Int>() || abs_type->isa<UInt>());
    }
    case ops::OP_DTYPE::DT_FLOAT: {
      return abs_arg->isa<abstract::AbstractScalar>() && (abs_type->isa<Float>() || abs_type->isa<BFloat>());
    }
    case ops::OP_DTYPE::DT_NUMBER: {
      return abs_arg->isa<abstract::AbstractScalar>() && abs_type->isa<Number>();
    }
    case ops::OP_DTYPE::DT_STR: {
      return abs_arg->isa<abstract::AbstractScalar>() && abs_type->isa<String>();
    }
    case ops::OP_DTYPE::DT_TENSOR: {
      return abs_arg->isa<abstract::AbstractTensor>();
    }
    case ops::OP_DTYPE::DT_TYPE: {
      return abs_arg->isa<abstract::AbstractType>() && abs_type->isa<Type>();
    }
    default: {
      return ValidateArgsSequenceType(abs_arg, type_arg);
    }
  }
  return false;
}

bool ValidateArgOptional(const abstract::AbstractBasePtr &abs_arg, const ops::OpInputArg &input_arg) {
  if (!input_arg.is_optional_) {
    return false;
  }
  auto abs_type = abs_arg->BuildType();
  MS_EXCEPTION_IF_NULL(abs_type);
  return abs_type->isa<TypeNone>();
}

bool HasAbstractUndetermined(const abstract::AbstractBasePtr &abs) {
  if (abs->isa<abstract::AbstractSequence>()) {
    auto abs_seq = abs->cast<abstract::AbstractSequencePtr>();
    return std::any_of(abs_seq->elements().cbegin(), abs_seq->elements().cend(), HasAbstractUndetermined);
  }
  return abs->IsSameTypeId(abstract::AbstractUndetermined::kTypeId);
}

ValuePtr GetArgDefaultValue(const std::string &prim_name, const std::string &arg_name) {
  static const py::dict op_default_dict = GetOpDefaultDict();
  if (!op_default_dict.contains(py::str(prim_name))) {
    return nullptr;
  }
  py::dict prim_default_dict = op_default_dict[py::str(prim_name)];
  if (!prim_default_dict.contains(py::str(arg_name))) {
    return nullptr;
  }
  auto default_value = prim_default_dict[py::str(arg_name)];
  ValuePtr converted_ret = nullptr;
  bool converted = parse::ConvertData(default_value, &converted_ret);
  if (!converted) {
    const std::string &default_name = py::str(default_value);
    MS_EXCEPTION(ValueError) << "For Operator[" << prim_name << "], '" << default_name
                             << "' is not supported as the default value for '" << arg_name << "'.";
  }
  return converted_ret;
}

void DoTransPrimitiveFunction::InitOpDef() {
  if (op_def_ != nullptr) {
    return;
  }
  op_def_ = ops::GetOpDef(prim_name_);
  if (op_def_ == nullptr) {
    MS_LOG(INTERNAL_EXCEPTION) << "DoTransPrimitiveFunction only supports Primitive with OpDef, but got " << prim_name_;
  }
  AddLabels();
  AddSignatures(op_def_->signatures_);
  for (const auto &op_arg : op_def_->args_) {
    if (op_arg.as_init_arg_) {
      (void)op_init_args_.emplace_back(op_arg);
    } else {
      (void)op_call_args_.emplace_back(op_arg);
    }
  }
  MS_LOG(ERROR) << "Do transform for operator[" << prim_name_ << "] with op_init_args_ size '"
                << "' and op_call_args_ size '" << "'.";
}

void DoTransPrimitiveFunction::AddSignatures(const std::vector<Signature> &signatures) const {
  prim_func_->set_signatures(signatures);
  prim_func_->set_has_signature(!signatures.empty());
}

void DoTransPrimitiveFunction::AddLabels() const {
  static const py::dict op_labels = GetOpLabelsDict();
  if (!op_labels.contains(py::str(prim_name_))) {
    return;
  }
  py::dict labels = op_labels[py::str(prim_name_)];
  for (const auto &p : labels) {
    auto attr_name = py::cast<std::string>(p.first);
    auto attr_obj = py::reinterpret_borrow<py::object>(p.second);
    ValuePtr converted_ret = nullptr;
    bool converted = parse::ConvertData(attr_obj, &converted_ret);
    if (!converted) {
      MS_LOG(INTERNAL_EXCEPTION) << "For operator[" << prim_name_ << "], convert python obj failed with {" << attr_name
                                 << ": " << py::str(attr_obj) << "}.";
    }
    MS_LOG(ERROR) << "For operator[" << prim_name_ << "], add label {" << attr_name << ": " << converted_ret->ToString()
                  << "}.";
    (void)prim_func_->AddAttr(attr_name, converted_ret);
  }
}

AnfNodePtrList DoTransPrimitiveFunction::GenerateInitArgsForPrimitivePy() const {
  if (prim_py_ == nullptr) {
    MS_LOG(INTERNAL_EXCEPTION) << "Expect DoTransPrimitiveFunction with PrimitivePy";
  }
  MS_LOG(ERROR) << "Gererate call args for primitive_py '" << prim_py_->ToString();
  AnfNodePtrList init_args_nodes;
  auto obj = prim_py_->GetPyObj();
  for (const auto &init_arg : op_init_args_) {
    auto arg_name = init_arg.arg_name_;
    py::object arg_value = py::getattr(obj, common::SafeCStr(arg_name));
    ValuePtr converted_ret = nullptr;
    bool converted = parse::ConvertData(arg_value, &converted_ret);
    if (!converted) {
      MS_LOG(INTERNAL_EXCEPTION) << "For operator[" << prim_name_ << "], cannot convert initialization argument {"
                                 << arg_name << ": " << py::str(arg_value) << "}.";
    }
    MS_LOG(ERROR) << "For operator[" << prim_name_ << "], generate init arg {" << arg_name
                  << "': " << converted_ret->ToString() << "}.";
    (void)init_args_nodes.emplace_back(NewValueNode(converted_ret));
  }
  return init_args_nodes;
}

AnfNodePtrList DoTransPrimitiveFunction::GenerateCallArgsForPrimitivePy(const AnfNodePtrList &cnode_inputs) const {
  MS_LOG(ERROR) << "Gererate call args for primitive_py '" << prim_py_->ToString()
                << "' with cnode inputs: " << BuildArgsListInfo(cnode_inputs);
  constexpr size_t index_op = 0;
  constexpr size_t index_data = 1;
  constexpr size_t index_partial_input = 2;
  auto op_node = cnode_inputs[index_op];
  if (IsPrimitiveCNode(op_node, prim::kPrimPartial)) {
    // The input may be a Partial node, such as {{prim::kPrimPartial, prim::kPrimRank, x}} -> {prim::kPrimRank, x}.
    AnfNodePtrList partial_call_args;
    auto op_cnode = op_node->cast<CNodePtr>();
    (void)std::transform(op_cnode->weak_inputs().cbegin() + index_partial_input, op_cnode->weak_inputs().cend(),
                         std::back_inserter(partial_call_args), ConvertWeakNode);
    (void)std::copy(cnode_inputs.cbegin() + index_data, cnode_inputs.cend(), std::back_inserter(partial_call_args));
    return partial_call_args;
  }
  if (IsGetAttrNode(op_node)) {
    // The input may be a GetAttr node, such as x.abs(): {{prim::kPrimGetAttr, x, abs}} -> {prim::kPrimAbs, x}
    AnfNodePtrList getattr_call_args(cnode_inputs.begin() + index_data, cnode_inputs.end());
    return getattr_call_args;
  }
  AnfNodePtrList call_args(cnode_inputs.cbegin() + index_data, cnode_inputs.cend());
  return call_args;
}

AnfNodePtrList DoTransPrimitiveFunction::GetArgsList(const AnfNodePtrList &cnode_inputs, const EvalFunc &eval_func,
                                                     const FuncGraphPtr &fg) const {
  AnfNodePtrList args_list;
  if (prim_py_ != nullptr) {
    // {T_PrimPy, input1, input2, ...}
    auto init_args_list = GenerateInitArgsForPrimitivePy();
    args_list = GenerateCallArgsForPrimitivePy(cnode_inputs);
    args_list = GenerateDefaultArgs(args_list, eval_func, fg, false);
    (void)std::copy(init_args_list.cbegin(), init_args_list.cend(), std::back_inserter(args_list));
  } else {
    // {T_Prim, input1, input2, ..., arg1, arg2, ...}
    constexpr size_t index_data = 1;
    (void)std::copy(cnode_inputs.cbegin() + index_data, cnode_inputs.cend(), std::back_inserter(args_list));
  }
  if (args_list.size() != op_call_args_.size() + op_init_args_.size()) {
    MS_EXCEPTION(TypeError) << "For operator[" << prim_name_
                            << "], the number of inputs and init args (including default arguments) should be "
                            << op_call_args_.size() << " and " << op_init_args_.size() << ", but got "
                            << args_list.size();
  }
  MS_LOG(ERROR) << "For operator[" << prim_name_ << "] with old cnode: " << BuildArgsListInfo(cnode_inputs)
                << ", the converted args list are " << BuildArgsListInfo(args_list);
  return args_list;
}

AnfNodePtr DoTransPrimitiveFunction::DoArgHandler(const ops::OpInputArg &op_arg, const AnfNodePtr &node,
                                                  const EvalFunc &eval_func, const FuncGraphPtr &fg) const {
  auto abs = eval_func(node);
  MS_EXCEPTION_IF_NULL(abs);
  if (op_arg.arg_handler_.empty() || (op_arg.is_optional_ && abs->isa<abstract::AbstractNone>())) {
    return node;
  }
  MS_LOG(ERROR) << "For operator[" << prim_name_ << "], do arg_handler for '" << op_arg.arg_name_ << " with "
                << op_arg.arg_handler_ << ".";
  const auto arg_handler_func = prim::GetPythonOps(op_arg.arg_handler_, parse::PYTHON_MOD_PRIMITIVE_ARG_HANDLER_MODULE);
  if (arg_handler_func->isa<Primitive>()) {
    return fg->NewCNodeInOrder(
      {NewValueNode(arg_handler_func), NewValueNode(prim_name_), NewValueNode(op_arg.arg_name_), node});
  }
  auto arg_handler_fg = dyn_cast<FuncGraph>(arg_handler_func);
  MS_EXCEPTION_IF_NULL(arg_handler_fg);
  arg_handler_fg->set_manager(fg->manager());
  return fg->NewCNodeInOrder(
    {NewValueNode(arg_handler_fg), NewValueNode(prim_name_), NewValueNode(op_arg.arg_name_), node});
}

AnfNodePtr DoTransPrimitiveFunction::DoTypeCast(const ops::OpInputArg &op_arg, const AnfNodePtr &node,
                                                const abstract::AbstractBasePtr &abs, const FuncGraphPtr &fg) const {
  // Check arg type.
  if (ValidateArgOptional(abs, op_arg) || ValidateArgsType(abs, op_arg.arg_dtype_) || HasAbstractUndetermined(abs) ||
      fallback::ContainsSequenceAnyType(abs)) {
    return node;
  }
  // Do type cast.
  for (const auto &cast_dtype : op_arg.cast_dtype_) {
    if (ValidateArgsType(abs, cast_dtype)) {
      MS_LOG(ERROR) << "For operator[" << prim_name_ << "], do type_cast for '" << op_arg.arg_name_ << "' from "
                    << ops::OpDtypeToString(cast_dtype) << " to " << ops::OpDtypeToString(op_arg.arg_dtype_) << ".";
      auto type_cast_func =
        prim::GetPythonOps(parse::PYTHON_MOD_PRIMITIVE_OP_TYPE_CAST, parse::PYTHON_MOD_PRIMITIVE_ARG_DTYPE_CAST_MODULE);
      auto type_cast_fg = dyn_cast<FuncGraph>(type_cast_func);
      MS_EXCEPTION_IF_NULL(type_cast_fg);
      type_cast_fg->set_manager(fg->manager());
      return fg->NewCNodeInOrder(
        {NewValueNode(type_cast_fg), node, NewValueNode(static_cast<int64_t>(op_arg.arg_dtype_))});
    }
  }
  return nullptr;
}

void DoTransPrimitiveFunction::DoSignatureForCallArgs(const EvalFunc &eval_func, const FuncGraphPtr &fg,
                                                      AnfNodePtrList *args_list) {
  AnfNodePtrList call_args_list;
  AbstractBasePtrList call_abs_list;
  for (size_t i = 0; i < op_call_args_.size(); ++i) {
    auto call_node = (*args_list)[i];
    (void)call_args_list.emplace_back(call_node);
    (void)call_abs_list.emplace_back(eval_func(call_node));
  }
  call_args_list = prim::GetNewInputsBySignatures(fg, prim_name_, prim_func_, call_abs_list, call_args_list);
  for (size_t i = 0; i < op_call_args_.size(); ++i) {
    (*args_list)[i] = call_args_list[i];
  }
  MS_LOG(ERROR) << "For operator[" << prim_name_ << "], do signature and get" << BuildArgsListInfo(*args_list);
}

AnfNodePtrList DoTransPrimitiveFunction::GenerateDefaultArgs(const AnfNodePtrList &args_list, const EvalFunc &eval_func,
                                                             const FuncGraphPtr &fg, bool check_init) const {
  AnfNodePtrList nodes;
  std::map<std::string, AnfNodePtr> key_map;
  auto op_args = check_init ? op_init_args_ : op_call_args_;
  if (args_list.size() > op_args.size()) {
    MS_EXCEPTION(TypeError) << BuildErrorMsgForDefaultArgs(prim_name_, op_args.size(), args_list.size(), check_init);
  }
  for (size_t idx = 0; idx < args_list.size(); ++idx) {
    auto input = args_list[idx];
    if (HasAbstractMonad(input) || IsPrimitiveCNode(input, prim::kPrimUpdateState) || IsValueNode<Monad>(input)) {
      continue;
    }
    auto input_abs = eval_func(input);
    if (input_abs->isa<abstract::AbstractKeywordArg>()) {
      auto input_kwarg_abs = input_abs->cast<abstract::AbstractKeywordArgPtr>();
      const auto &key = input_kwarg_abs->get_key();
      bool is_key_valid = std::any_of(op_args.cbegin(), op_args.cend(),
                                      [&key](const ops::OpInputArg &op_arg) { return key == op_arg.arg_name_; });
      if (is_key_valid) {
        const auto &kwarg_value =
          fg->NewCNodeInOrder({NewValueNode(prim::kPrimExtractKeywordArg), NewValueNode(key), input});
        key_map[key] = kwarg_value;
      } else {
        MS_LOG(EXCEPTION) << "For operator[ " << prim_name_ << "], got an unexpected keyword argument '" << key << "'.";
      }
    } else {
      (void)nodes.emplace_back(input);
    }
  }
  if (nodes.size() < op_args.size()) {
    for (size_t i = nodes.size(); i < op_args.size(); ++i) {
      auto op_arg = op_args[i];
      auto arg_name = op_arg.arg_name_;
      auto iter = key_map.find(arg_name);
      if (iter != key_map.end()) {
        (void)nodes.emplace_back(iter->second);
        (void)key_map.erase(arg_name);
        MS_LOG(ERROR) << "For operator[" << prim_name_ << "], get keyword arg with key '" << arg_name << "'.";
      } else {
        auto default_arg = GetArgDefaultValue(prim_name_, arg_name);
        if (default_arg == nullptr) {
          MS_EXCEPTION(TypeError) << BuildErrorMsgForDefaultArgs(prim_name_, op_args.size(), args_list.size(),
                                                                 check_init);
        }
        (void)nodes.emplace_back(NewValueNode(default_arg));
        MS_LOG(ERROR) << "For operator[" << prim_name_ << "], get default arg: {" << arg_name << ": "
                      << default_arg->ToString() << "}.";
      }
    }
  }
  return nodes;
}

CNodePtr DoTransPrimitiveFunction::DoTransform(const AnfNodePtrList &cnode_inputs, const EvalFunc &eval_func,
                                               const FuncGraphPtr &fg) {
  // Initialize OpDef.
  InitOpDef();
  // Get call args and init args.
  MS_EXCEPTION_IF_NULL(fg);
  AnfNodePtrList args_list = GetArgsList(cnode_inputs, eval_func, fg);
  // Do arg_handler
  for (size_t i = 0; i < args_list.size(); ++i) {
    const auto &op_arg = op_def_->args_[i];
    // If DoTransPrimitiveFunction is from PrimitivePy, arg_handler for init args has been completed on the python side.
    bool is_prim_py_init_arg = prim_py_ != nullptr && op_arg.as_init_arg_;
    if (!is_prim_py_init_arg) {
      args_list[i] = DoArgHandler(op_arg, args_list[i], eval_func, fg);
    }
  }
  // Do type_cast.
  abstract::AbstractBasePtrList args_abs_list;
  (void)std::transform(args_list.cbegin(), args_list.cend(), std::back_inserter(args_abs_list), eval_func);
  for (size_t i = 0; i < args_list.size(); ++i) {
    auto type_cast_node = DoTypeCast(op_def_->args_[i], args_list[i], args_abs_list[i], fg);
    if (type_cast_node == nullptr) {
      std::vector<std::string> op_type_list;
      (void)std::transform(args_abs_list.cbegin(), args_abs_list.cend(), std::back_inserter(op_type_list),
                           [](const AbstractBasePtr &arg_abs) { return BuilidArgsTypeString(arg_abs); });
      MS_EXCEPTION(TypeError) << ops::BuildOpErrorMsg(op_def_, op_type_list);
    }
    args_list[i] = type_cast_node;
  }
  // Do signature for call args.
  if (use_signature_) {
    DoSignatureForCallArgs(eval_func, fg, &args_list);
  }
  (void)args_list.insert(args_list.begin(), NewValueNode(prim_func_));
  MS_LOG(ERROR) << "For operator[" << prim_name_ << "], do transform with cnode: " << BuildArgsListInfo(cnode_inputs)
                << ", and get new cnode: " << BuildArgsListInfo(args_list);
  return fg->NewCNodeInOrder(args_list);
}

AnfNodePtrList DoTransPrimitiveFunction::GetDoTransInputsByPrimInstance(const AnfNodePtrList &call_args_list,
                                                                        const AnfNodePtr &prim_instance_node,
                                                                        const EvalFunc &eval_func,
                                                                        const FuncGraphPtr &fg) {
  // Initialize OpDef.
  InitOpDef();
  // Add default args to call args.
  auto do_trans_inputs = GenerateDefaultArgs(call_args_list, eval_func, fg, false);
  // Add init args.
  auto prim_instance_cnode = prim_instance_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(prim_instance_cnode);
  AnfNodePtrList init_args_list;
  constexpr auto input_start_index = 1;
  (void)std::transform(prim_instance_cnode->weak_inputs().cbegin() + input_start_index,
                       prim_instance_cnode->weak_inputs().cend(), std::back_inserter(init_args_list), ConvertWeakNode);
  // Add default args to init args.
  init_args_list = GenerateDefaultArgs(init_args_list, eval_func, fg, true);
  (void)std::copy(init_args_list.cbegin(), init_args_list.cend(), std::back_inserter(do_trans_inputs));
  return do_trans_inputs;
}
}  // namespace prim
}  // namespace mindspore
