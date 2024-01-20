/**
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

#include "pipeline/pynative/grad/variable.h"
#include "pipeline/pynative/grad/ir/ir_utils.h"
#include "pipeline/pynative/pynative_utils.h"

namespace mindspore::pynative::autograd {
namespace {
bool ExistTensor(const ValuePtr &value) {
  if (value->isa<tensor::Tensor>()) {
    return true;
  } else if (value->isa<ValueSequence>()) {
    const auto &seq = value->cast<ValueSequencePtr>()->value();
    return std::any_of(seq.begin(), seq.end(), [](const auto &v) { return ExistTensor(v); });
  }
  return false;
}

void FlattenArgs(const ValuePtr &arg, ValuePtrList *flatten_args) {
  if (!arg->isa<ValueSequence>()) {
    (void)flatten_args->emplace_back(arg);
    return;
  } else {
    if (ExistTensor(arg)) {
      auto seq = arg->cast<ValueSequencePtr>();
      for (const auto &val : seq->value()) {
        FlattenArgs(val, flatten_args);
      }
    } else {
      (void)flatten_args->emplace_back(arg);
    }
  }
}
}  // namespace

ValuePtrList FlattenArgs(const ValuePtrList &args) {
  ValuePtrList flatten_args;
  flatten_args.reserve(args.size());
  for (const auto &arg : args) {
    FlattenArgs(arg, &flatten_args);
  }
  return flatten_args;
}

void FuncNode::UpdateNextEdges(const ValuePtrList &inputs) {
  MS_LOG(DEBUG) << "Get input size " << inputs.size();
  next_edges_.reserve(inputs.size());
  gradient_index_.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &value = inputs[i];
    if (value->isa<tensor::Tensor>()) {
      auto tensor = value->cast<tensor::TensorPtr>();
      auto auto_grad_meta_data = tensor->auto_grad_meta_data();
      MS_EXCEPTION_IF_NULL(auto_grad_meta_data);
      auto variable = auto_grad_meta_data->variable();
      if (variable == nullptr || (variable != nullptr && !variable->is_need_grad())) {
        continue;
      }
      MS_LOG(DEBUG) << "Add next edge for tensor " << tensor->id();
      (void)next_edges_.emplace_back(Edge(variable, auto_grad_meta_data->output_index()));
      (void)gradient_index_.emplace_back(i);
    }
    // to do sparse tensor.
  }
}

TensorPtrList FuncNode::PostProcess(const ValuePtrList &gradient_value) {
  TensorPtrList gradients;
  ValuePtrList flatten_values = FlattenArgs(gradient_value);
  gradients.reserve(flatten_values.size());
  for (const auto index : gradient_index_) {
    if (index >= flatten_values.size()) {
      MS_LOG(EXCEPTION) << "Inputs gradient index should smaller than flatten_values size!";
    }
    auto val = flatten_values[index];
    auto gradient_tensor = flatten_values[index]->cast<tensor::TensorPtr>();
    (void)gradients.emplace_back(gradient_tensor);
  }
  return gradients;
}

std::string FuncVariable::ToString() const {
  std::ostringstream buf;
  buf << "Variable name: " << func_node()->name() << ", is_need_grad: " << is_need_grad()
      << ", is_need_propagate: " << is_need_propagate() << " is_leaf: " << is_leaf() << "\n";
  for (size_t i = 0; i < func_node()->next_edges().size(); ++i) {
    auto last_variable = func_node()->next_edges()[i].variable;
    auto index = func_node()->next_edges()[i].input_index;
    buf << "Last edge: " << i << ", variable name: " << last_variable->func_node()->name() << "output index: " << index
        << "\n";
  }
  return buf.str();
}

AnfNodePtr IrVariable::RealDout() {
  if (static_cast<bool>(MS_UNLIKELY(IsZerosLikeNode(ir_function_node()->accumulate_dout())))) {
    ir_function_node()->set_accumulate_dout(BuildSpecialNode(ir_function_node()->tape(), out_value(),
                                                             ir_function_node()->accumulate_dout()->abstract(),
                                                             SpecialType::kZerosLikeType));
  }
  const auto &accumulate_dout = ir_function_node()->accumulate_dout();
  const auto &dout_abs = accumulate_dout->abstract();
  MS_EXCEPTION_IF_NULL(dout_abs);
  // For input, if it is a sparsetensor, we need return a sparsetensor.
  if (out_value()->isa<tensor::Tensor>() || dout_abs->isa<abstract::AbstractSparseTensor>()) {
    return accumulate_dout;
  } else if (out_value()->isa<tensor::MetaSparseTensor>()) {
    return BuildSparseTensorNode(ir_function_node()->tape(), out_value(), accumulate_dout);
  }
  return accumulate_dout;
}

std::string IrVariable::ToString() const {
  std::ostringstream buf;
  buf << "Variable id: " << PyNativeAlgo::Common::GetIdByValue(out_value()) << ", is_need_grad: " << is_need_grad()
      << ", is_need_propagate: " << is_need_propagate() << ", is_leaf: " << is_leaf();
  for (size_t i = 0; i < ir_function_node()->next_edges().size(); ++i) {
    auto last_variable = ir_function_node()->next_edges()[i].first;
    auto din = ir_function_node()->next_edges()[i].second;
    buf << ", next edge variable id: " << PyNativeAlgo::Common::GetIdByValue(last_variable->out_value())
        << " din: " << din->DebugString();
  }
  return buf.str();
}
}  // namespace mindspore::pynative::autograd