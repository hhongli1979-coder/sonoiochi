/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "frontend/operator/composite/do_trans_primitive.h"

#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <algorithm>
#include "include/common/fallback.h"
#include "include/common/utils/primfunc_utils.h"
#include "ir/signature.h"
#include "ir/core_ops_primitive.h"
#include "ops/op_def.h"
#include "pipeline/jit/ps/fallback.h"
#include "pipeline/jit/ps/parse/parse_base.h"
#include "pipeline/jit/ps/static_analysis/prim.h"
#include "pipeline/jit/ps/static_analysis/prim_utils.h"
#include "frontend/operator/ops.h"
#include "frontend/operator/composite/do_signature.h"
#include "frontend/operator/composite/functional_overload.h"

namespace mindspore {
namespace prim {
namespace {
void PrintNodes(const AnfNodePtrList &node_list, const std::string &info) {
  MS_LOG(DEBUG) << "======== " << info << " ========";
  for (const auto &node : node_list) {
    MS_LOG(DEBUG) << "node: " << node->DebugString(2);
  }
  MS_LOG(DEBUG) << "======== \n";
}

AnfNodePtr ConvertWeakNode(const AnfNodeWeakPtr &weak_node) {
  const auto &node = weak_node.lock();
  MS_EXCEPTION_IF_NULL(node);
  return node;
}

void AddLabelsToPrimitiveFunction(const PrimitivePtr &prim_func) {
  MS_EXCEPTION_IF_NULL(prim_func);
  const auto &prim_name = prim_func->name();
  py::module mod = py::module::import(parse::PYTHON_MOD_PRIMITIVE_OP_CREATE_INSTANCE_HELPER_MODULE);
  if (!py::hasattr(mod, parse::PYTHON_MOD_PRIMITIVE_OP_LABELS_DICT)) {
    MS_LOG(INTERNAL_EXCEPTION) << "Can not found " << parse::PYTHON_MOD_PRIMITIVE_OP_LABELS_DICT << " in "
                               << parse::PYTHON_MOD_PRIMITIVE_OP_CREATE_INSTANCE_HELPER_MODULE << ".";
  }
  py::dict op_labels = mod.attr(parse::PYTHON_MOD_PRIMITIVE_OP_LABELS_DICT);
  if (!op_labels.contains(py::str(prim_name))) {
    return;
  }
  py::dict labels = op_labels[py::str(prim_name)];
  for (const auto &p : labels) {
    auto attr_name = py::cast<std::string>(p.first);
    if (prim_func->HasAttr(attr_name)) {
      continue;
    }
    auto attr_obj = py::reinterpret_borrow<py::object>(p.second);
    ValuePtr converted_ret = nullptr;
    bool converted = parse::ConvertData(attr_obj, &converted_ret);
    if (!converted) {
      MS_LOG(INTERNAL_EXCEPTION) << "Failed to add labels to primitive [" << prim_name
                                 << "], attribute name:" << attr_name << ", attribute value:" << py::str(attr_obj)
                                 << ", attribute type:"
                                 << py::cast<std::string>(attr_obj.attr("__class__").attr("__name__"));
    }
    MS_LOG(DEBUG) << "Add attr {" << attr_name << ": " << converted_ret->ToString() << "} to " << prim_name;
    (void)prim_func->AddAttr(attr_name, converted_ret);
  }
}

inline int64_t OpDtypeToInt(ops::OP_DTYPE dtype) { return static_cast<int64_t>(dtype); }

AnfNodePtr ImplTypeCast(const std::string &op_name, const AnfNodePtr &node, const ops::OpInputArg &op_arg,
                        const FuncGraphPtr &fg) {
  const auto convert_func =
    prim::GetPythonOps(parse::PYTHON_MOD_PRIMITIVE_OP_TYPE_CAST, parse::PYTHON_MOD_PRIMITIVE_ARG_DTYPE_CAST_MODULE);
  MS_LOG(DEBUG) << "Type cast for '" << op_arg.arg_name_ << "' of Primitive[" << op_name << "] with "
                << convert_func->ToString();
  auto convert_fg = dyn_cast<FuncGraph>(convert_func);
  MS_EXCEPTION_IF_NULL(convert_fg);
  convert_fg->set_manager(fg->manager());
  auto res = fg->NewCNodeAfter(node, {NewValueNode(convert_fg), node, NewValueNode(OpDtypeToInt(op_arg.arg_dtype_))});
  res->set_debug_info(node->debug_info());
  return res;
}

AnfNodePtr ImplArgHandler(const std::string &op_name, const AnfNodePtr &node, const ops::OpInputArg &op_arg,
                          const FuncGraphPtr &fg) {
  const auto arg_handler_func = prim::GetPythonOps(op_arg.arg_handler_, parse::PYTHON_MOD_PRIMITIVE_ARG_HANDLER_MODULE);
  MS_LOG(DEBUG) << "Do arg_handler for '" << op_arg.arg_name_ << "' of Primitive[" << op_name << "] with "
                << arg_handler_func->ToString();
  if (arg_handler_func->isa<Primitive>()) {
    auto arg_handler_prim = dyn_cast<Primitive>(arg_handler_func);
    auto res = fg->NewCNodeAfter(
      node, {NewValueNode(arg_handler_prim), NewValueNode(op_name), NewValueNode(op_arg.arg_name_), node});
    res->set_debug_info(node->debug_info());
    return res;
  }
  auto arg_handler_fg = dyn_cast<FuncGraph>(arg_handler_func);
  MS_EXCEPTION_IF_NULL(arg_handler_fg);
  arg_handler_fg->set_manager(fg->manager());
  auto res = fg->NewCNodeAfter(
    node, {NewValueNode(arg_handler_fg), NewValueNode(op_name), NewValueNode(op_arg.arg_name_), node});
  res->set_debug_info(node->debug_info());
  return res;
}

std::string BuildOpArgsStr(const ops::OpDefPtr &op_def, const abstract::AbstractBasePtrList &abs_list) {
  std::vector<std::string> op_type_list;
  (void)std::transform(
    abs_list.cbegin(), abs_list.cend(), std::back_inserter(op_type_list),
    [](const abstract::AbstractBasePtr &op_abs) { return BuildArgsTypeString(op_abs->BuildType()); });
  return ops::BuildOpErrorMsg(op_def, op_type_list);
}

template <typename T>
bool HasAbstractType(const abstract::AbstractBasePtr &abs) {
  if (abs->isa<abstract::AbstractSequence>()) {
    auto abs_seq = abs->cast<abstract::AbstractSequencePtr>();
    return std::any_of(abs_seq->elements().cbegin(), abs_seq->elements().cend(), HasAbstractType<T>);
  }
  return abs->IsSameTypeId(T::kTypeId);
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
  for (const auto &abs_elem : abs->elements()) {
    if (!ValidateArgsType(abs_elem, type_elem)) {
      return false;
    }
  }
  return true;
}

bool ValidateArgsSequenceType(const abstract::AbstractBasePtr &abs_arg, ops::OP_DTYPE type_arg) {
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
      MS_EXCEPTION(ValueError) << "Unknown op dtype " << EnumToString(type_arg);
    }
  }
}
}  // namespace

bool ValidateArgOptional(const abstract::AbstractBasePtr &abs_arg, const ops::OpInputArg &input_arg) {
  if (!input_arg.is_optional_) {
    return false;
  }
  auto abs_type = abs_arg->BuildType();
  MS_EXCEPTION_IF_NULL(abs_type);
  return abs_type->isa<TypeNone>();
}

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

bool MatchPrimitiveArgType(const abstract::AbstractBasePtr &abs, const ops::OpInputArg &input_arg) {
  // Skip if abstract contains Undetermined or Any.
  if (HasAbstractType<abstract::AbstractUndetermined>(abs) || fallback::ContainsSequenceAnyType(abs)) {
    return true;
  }
  // The input matches the expected dtype.
  return ValidateArgOptional(abs, input_arg) || ValidateArgsType(abs, input_arg.arg_dtype_);
}

DoTransPrimitive::DoTransPrimitive(const PrimitivePtr &prim)
    : Primitive("T-PrimFunc-" + prim->name()), op_name_(prim->name()) {
  if (prim->isa<PrimitivePy>()) {
    prim_func_ = std::make_shared<Primitive>(*prim);
    attached_prim_py_ = prim->cast<PrimitivePyPtr>();
  } else {
    prim_func_ = prim;
  }
}

std::string DoTransPrimitive::op_name() { return op_name_; }

void DoTransPrimitive::set_ignore_arg_handler(bool flag) { ignore_arg_handler_ = flag; }

void DoTransPrimitive::Init() {
  op_def_ = ops::GetOpDef(op_name_);
  if (op_def_ == nullptr) {
    MS_LOG(INTERNAL_EXCEPTION) << "DoTransPrimitive only supports Primitive with OpDef, but got " << op_name_ << ".";
  }
  if (attached_prim_py_ == nullptr) {
    AddLabelsToPrimitiveFunction(prim_func_);
    const auto &arg_signatures = op_def_->signatures_;
    prim_func_->set_signatures(arg_signatures);
    prim_func_->set_has_signature(!arg_signatures.empty());
  }
  bool exist_rw_write = std::any_of(op_def_->signatures_.begin(), op_def_->signatures_.end(),
                                    [](const Signature &sig) { return sig.rw == SignatureEnumRW::kRWWrite; });
  if (exist_rw_write) {
    prim_func_->set_inplace_prim(true);
  }
}

void DoTransPrimitive::GenerateInitArgsForPrimitivePy(AnfNodePtrList *input_nodes) {
  MS_LOG(DEBUG) << "Generate init args for operator[" << op_name_ << "] with " << attached_prim_py_->ToString();
  MS_EXCEPTION_IF_NULL(attached_prim_py_);
  const auto &obj = attached_prim_py_->GetPyObj();
  for (const auto &op_arg : op_def_->args_) {
    if (op_arg.as_init_arg_) {
      const auto &arg_name = op_arg.arg_name_;
      py::object arg_value = py::getattr(obj, common::SafeCStr(arg_name));
      ValuePtr converted_ret = nullptr;
      bool converted = parse::ConvertData(arg_value, &converted_ret);
      if (!converted) {
        MS_LOG(INTERNAL_EXCEPTION) << "Failed to get attribute '" << arg_name << "' for "
                                   << attached_prim_py_->ToString() << " with arg_value " << py::str(arg_value) << ".";
      }
      (void)input_nodes->emplace_back(NewValueNode(converted_ret));
    }
  }
}

void DoTransPrimitive::GenerateCallArgsForPrimitivePy(const AnfNodePtrList &cnode_inputs, const EvalFunc &eval_func,
                                                      AnfNodePtrList *input_nodes) {
  MS_LOG(DEBUG) << "Generate call args for operator[" << op_name_ << "].";
  constexpr size_t index_op = 0;
  constexpr size_t index_data = 1;
  const auto &op_node = cnode_inputs[index_op];
  if (IsPrimitiveCNode(op_node, prim::kPrimPartial)) {
    // The input may be a Partial node, such as {{prim::kPrimPartial, prim::kPrimRank, x}} -> {prim::kPrimRank, x}.
    auto op_cnode = op_node->cast<CNodePtr>();
    constexpr size_t index_partial_data = 2;
    (void)std::transform(op_cnode->weak_inputs().begin() + index_partial_data, op_cnode->weak_inputs().end(),
                         std::back_inserter(*input_nodes), ConvertWeakNode);
  } else if (abstract::IsGetAttrNode(op_node)) {
    auto op_abs = eval_func(op_node);
    MS_EXCEPTION_IF_NULL(op_abs);
    // The input may be a GetAttr node, such as x.abs(): {{prim::kPrimGetAttr, x, abs}} -> {prim::kPrimAbs, x}
    if (!op_abs->isa<abstract::PrimitiveAbstractClosure>()) {
      auto op_cnode = op_node->cast<CNodePtr>();
      (void)input_nodes->emplace_back(op_cnode->input(index_data));
    }
  }
  (void)std::copy(cnode_inputs.begin() + index_data, cnode_inputs.end(), std::back_inserter(*input_nodes));
}

AnfNodePtrList DoTransPrimitive::GetInputs(const CNodePtr &cnode, const EvalFunc &eval_func, const FuncGraphPtr &fg) {
  MS_LOG(DEBUG) << "Get inputs for Primitive[" << op_name_ << "] with cnode " << cnode->DebugString();
  AnfNodePtrList cnode_inputs;
  (void)std::transform(cnode->weak_inputs().begin(), cnode->weak_inputs().end(), std::back_inserter(cnode_inputs),
                       ConvertWeakNode);
  AnfNodePtrList input_nodes;
  if (attached_prim_py_ != nullptr) {
    GenerateCallArgsForPrimitivePy(cnode_inputs, eval_func, &input_nodes);
    PrintNodes(input_nodes, "GenerateCallArgsForPrimitivePy");
    GenerateInitArgsForPrimitivePy(&input_nodes);
    PrintNodes(input_nodes, "GenerateInitArgsForPrimitivePy");
  } else {
    // Ignore the first input which is primitive node.
    (void)std::copy(cnode_inputs.begin() + 1, cnode_inputs.end(), std::back_inserter(input_nodes));
    PrintNodes(input_nodes, "Get from cnode");
  }
  PrintNodes(input_nodes, "Before default");
  input_nodes = GeneratePrimitiveDefaultArgs(op_name_, input_nodes, op_def_->args_, eval_func, fg);
  auto required_size = op_def_->args_.size();
  if (input_nodes.size() != required_size) {
    MS_EXCEPTION(TypeError) << "For operator[" << op_name_ << "], the number of inputs and init arguments should be "
                            << required_size << ", but got " << input_nodes.size() << ".";
  }
  return input_nodes;
}

void DoTransPrimitive::ArgHandler(const EvalFunc &eval_func, const FuncGraphPtr &fg, AnfNodePtrList *input_nodes) {
  if (ignore_arg_handler_) {
    return;
  }
  MS_LOG(DEBUG) << "Arg handler for Primitive[" << op_name_ << "] with inputs size " << input_nodes->size();
  const auto &op_args = op_def_->args_;
  for (size_t i = 0; i < input_nodes->size(); ++i) {
    const auto &node = input_nodes->at(i);
    const auto &op_arg = op_args[i];
    if (op_arg.arg_handler_.empty()) {
      continue;
    }
    // If DoTransPrimitive is from PrimitivePy, arg_handler for init args has been completed on the python side.
    if (attached_prim_py_ != nullptr && op_args[i].as_init_arg_) {
      continue;
    }
    if (op_arg.is_optional_) {
      auto abs = eval_func(node);
      MS_EXCEPTION_IF_NULL(abs);
      if (abs->isa<abstract::AbstractNone>()) {
        continue;
      }
    }
    (*input_nodes)[i] = ImplArgHandler(op_name_, node, op_arg, fg);
  }
}

void DoTransPrimitive::TypeCast(const EvalFunc &eval_func, const FuncGraphPtr &fg, AnfNodePtrList *input_nodes) {
  MS_LOG(DEBUG) << "Type cast for Primitive[" << op_name_ << "] with inputs size " << input_nodes->size();
  const auto &op_args = op_def_->args_;
  abstract::AbstractBasePtrList abs_list;
  (void)std::transform(input_nodes->begin(), input_nodes->end(), std::back_inserter(abs_list), eval_func);
  for (size_t i = 0; i < input_nodes->size(); ++i) {
    const auto &node = input_nodes->at(i);
    const auto &op_arg = op_args[i];
    const auto &abs = abs_list[i];
    MS_EXCEPTION_IF_NULL(abs);
    if (MatchPrimitiveArgType(abs, op_arg)) {
      continue;
    }
    auto cast_dtypes = op_arg.cast_dtype_;
    const auto &it = std::find_if(cast_dtypes.begin(), cast_dtypes.end(),
                                  [&abs](const ops::OP_DTYPE &dtype) { return ValidateArgsType(abs, dtype); });
    if (it != cast_dtypes.end()) {
      int index = std::distance(cast_dtypes.begin(), it);
      (*input_nodes)[index] = ImplTypeCast(op_name_, node, op_arg, fg);
    } else {
      MS_EXCEPTION(TypeError) << BuildOpArgsStr(op_def_, abs_list);
    }
  }
}

void DoTransPrimitive::DoSignature(const EvalFunc &eval_func, const FuncGraphPtr &fg, const AnfNodePtr &old_cnode,
                                   AnfNodePtrList *input_nodes) {
  // If DoTransPrimitive is from PrimitivePy, do_signature has been completed before.
  if (attached_prim_py_ != nullptr) {
    return;
  }
  MS_LOG(DEBUG) << "Process signatures for Primitive[" << op_name_ << "] with inputs size " << input_nodes->size();
  std::vector<ops::OpInputArg> op_call_args;
  (void)std::copy_if(op_def_->args_.begin(), op_def_->args_.end(), std::back_inserter(op_call_args),
                     [](const ops::OpInputArg &op_arg) { return !op_arg.as_init_arg_; });
  AnfNodePtrList call_nodes;
  abstract::AbstractBasePtrList call_abs_list;
  (void)std::copy(input_nodes->begin(), input_nodes->begin() + op_call_args.size(), std::back_inserter(call_nodes));
  (void)std::transform(call_nodes.begin(), call_nodes.end(), std::back_inserter(call_abs_list), eval_func);
  call_nodes = prim::GetNewInputsBySignatures(fg, op_name_, prim_func_, call_abs_list, call_nodes, old_cnode);
  (void)std::copy(call_nodes.begin(), call_nodes.end(), input_nodes->begin());
}

CNodePtr DoTransPrimitive::Run(const CNodePtr &cnode, const EvalFunc &eval_func, const FuncGraphPtr &fg) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(fg);

  Init();
  auto input_nodes = GetInputs(cnode, eval_func, fg);
  PrintNodes(input_nodes, "GetInputs");
  ArgHandler(eval_func, fg, &input_nodes);
  PrintNodes(input_nodes, "ArgHandler");
  DoSignature(eval_func, fg, cnode, &input_nodes);
  PrintNodes(input_nodes, "DoSignature");
  TypeCast(eval_func, fg, &input_nodes);
  PrintNodes(input_nodes, "TypeCast");

  (void)input_nodes.insert(input_nodes.begin(), NewValueNode(prim_func_));
  auto prim_func_node = fg->NewCNodeInOrder(input_nodes);
  constexpr auto recursive_level = 2;
  MS_LOG(DEBUG) << "Convert DoTransPrimitive[" << op_name_ << "] to " << prim_func_node->DebugString(recursive_level)
                << ". The old node is " << cnode->DebugString(recursive_level);
  return prim_func_node;
}
}  // namespace prim
}  // namespace mindspore
