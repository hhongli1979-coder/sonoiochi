/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "pipeline/pynative/grad/func_builder.h"
#include "runtime/pynative/op_function/pyboost_grad_functions.h"

namespace mindspore::pynative {
namespace {
ValuePtrList VectorRefToValuePtrList(const VectorRef &outputs) {
  ValuePtrList real_outputs;
  real_outputs.reserve(outputs.size());
  (void)std::transform(outputs.begin(), outputs.end(), std::back_inserter(real_outputs), [](const BaseRef &val) {
    auto value = utils::cast<ValuePtr>(val);
    MS_EXCEPTION_IF_NULL(value);
    return value;
  });
  return real_outputs;
}

AbstractBasePtr SetAbstractValueToAnyValue(const AbstractBasePtr &abs) {
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractTensor>()) {
    abs->set_value(kValueAny);
  } else if (abs->isa<abstract::AbstractTuple>() || abs->isa<abstract::AbstractList>()) {
    const auto &abs_seq = abs->cast<abstract::AbstractSequencePtr>();
    for (const auto &elem : abs_seq->elements()) {
      (void)SetAbstractValueToAnyValue(elem);
    }
  } else if (abs->isa<abstract::AbstractDictionary>()) {
    const auto &abs_dic = abs->cast<abstract::AbstractDictionaryPtr>();
    for (const auto &elem : abs_dic->elements()) {
      (void)SetAbstractValueToAnyValue(elem.first);
      (void)SetAbstractValueToAnyValue(elem.second);
    }
  }
  return abs;
}
}  // namespace
NodePtr FuncBuilder::EmitOp(const PrimitivePtr &prim, const NodePtrList &inputs) {
  std::vector<ValuePtr> op_inputs;
  op_inputs.reserve(inputs.size());
  abstract::AbstractBasePtrList input_abs;
  input_abs.reserve(inputs.size());
  std::vector<InputType> input_mask;
  input_mask.reserve(inputs.size());
  for (const auto &input : inputs) {
    (void)op_inputs.emplace_back(input->Value());
    (void)input_abs.emplace_back(SetAbstractValueToAnyValue(input->abstract()));
    (void)input_mask.emplace_back(input->input_type());
  }
  VectorRef outputs;
  kernel::pyboost::OpRunnerInfo op_runner_info{.prim = prim,
                                               .device_target = device_target_,
                                               .inputs = op_inputs,
                                               .inputs_abs = input_abs,
                                               .inputs_mask = input_mask,
                                               .output_abs = nullptr};
  runtime::PyBoostOpExecute::GetInstance().Execute(&op_runner_info, &outputs);
  auto real_outputs = VectorRefToValuePtrList(outputs);
  ValuePtr value_result;
  if (real_outputs.size() != 1) {
    value_result = std::make_shared<ValueTuple>(std::move(real_outputs));
  } else {
    value_result = real_outputs[kIndex0];
  }
  auto result = NewFuncNode(value_result, InputType::kOpOutput);
  if (op_runner_info.output_abs != nullptr) {
    result->set_abstract(op_runner_info.output_abs);
  }
  return result;
}

NodePtr FuncBuilder::EmitValue(const ValuePtr &value) {
  auto node = NewFuncNode(value, InputType::kConstant);
  return node;
}

NodePtr FuncBuilder::TupleGetItem(const NodePtr &input, size_t i) {
  auto value = input->Value();
  if (!value->isa<ValueSequence>()) {
    MS_LOG(EXCEPTION) << "Input value should be sequence"
                      << "but got " << value->ToString();
  }
  auto seq = value->cast<ValueSequencePtr>();
  if (seq->size() <= i) {
    MS_LOG(EXCEPTION) << "Input value sequence size should > " << i << " but got " << value->ToString();
  }
  return NewFuncNode(seq->value()[i], InputType::kOpOutput);
}

NodePtr FuncBuilder::OutZeros(const NodePtr &node) { return NewFuncNode(kNone, InputType::kConstant); }

ValuePtr FuncBuilder::Ones(const ValuePtr &value) {
  NodePtrList inputs{NewFuncNode(value, InputType::kOpOutput)};
  return EmitOp(prim::kPrimOnesLike, inputs)->Value();
}

ValuePtr FuncBuilder::Zeros(const ValuePtr &value) {
  auto input = NewFuncNode(value, InputType::kInput);
  return ZerosLike(input)->Value();
}

NodePtr FuncBuilder::TupleGetItem(const NodePtr &input, const NodePtr &index) {
  auto value = index->Value();
  size_t i = GetValue<int64_t>(value);
  return TupleGetItem(input, i);
}

NodePtr FuncBuilder::MakeTuple(const NodePtrList &inputs) {
  ValuePtrList values;
  std::transform(inputs.begin(), inputs.end(), std::back_inserter(values),
                 [](const NodePtr &node) { return node->Value(); });
  auto value = std::make_shared<ValueTuple>(values);
  auto tuple_node = NewFuncNode(value, InputType::kOpOutput);
  return tuple_node;
}

void FuncBuilder::SetInputs(std::string instance_name, const std::vector<NodePtr> *inputs,
                            mindspore::HashMap<std::string, ValuePtr> *attrs_ptr) {
  instance_name_ = std::move(instance_name);
  inputs_ptr_ = inputs;
  attrs_ptr_ = attrs_ptr;
}

}  // namespace mindspore::pynative
