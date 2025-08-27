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

#include "pynative/grad/function/auto_generate/pyboost_native_grad_functions.h"
#include "runtime/pynative/op_executor.h"
#include "mindspore/ccsrc/pyboost/grad_functions/value_converter.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "include/common/utils/python_adapter.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "mindspore/ccsrc/include/utils/expander/node.h"
#include "pynative/grad/grad_utils.h"
#include "pynative/pynative_utils.h"
#include "mindspore/ccsrc/pyboost/grad_functions/pyboost_grad_functions.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"
#include "ir/dtype/tensor_type.h"
${ops_inc}
${include_op_header}

namespace mindspore {
namespace pynative {
device::DeviceType NativeFunc::device_target_ = device::DeviceType::kUnknown;

NodePtr NativeFunc::RunOpInVm(const PrimitivePtr &prim, const NodePtrList &inputs) {
  VectorRef args;
  std::transform(inputs.begin(), inputs.end(), std::back_inserter(args),
                 [](const auto &node) { return node->Value(); });
  py::gil_scoped_acquire gil;
  auto result = kernel::pyboost::PyBoostUtils::RunOperation(prim, args);
  if (utils::isa<PyObjectRef>(result)) {
    PyObjectRef py_ref = utils::cast<PyObjectRef>(result);
    py::object value = py_ref.object_;
    auto result_v = python_adapter::PyAdapterCallback::PyDataToValue(value);
    auto output_node = std::make_shared<expander::FuncNode>(result_v, InputType::kOpOutput, inputs[0]->emitter());
    return output_node;
  }
  MS_LOG(EXCEPTION) << "prim: " << prim->name() << "did not has vm op!";
}

NodePtr NativeFunc::RunOpDeprecated(const PrimitivePtr &prim, const NodePtrList &inputs) {
    std::vector<ValuePtr> input_values;
    std::vector<InputType> input_masks;
    input_values.reserve(inputs.size());
    input_masks.reserve(inputs.size());
    for (const auto &input : inputs) {
      (void)input_values.emplace_back(input->Value());
      (void)input_masks.emplace_back(input->input_type());
    }
    runtime::OpRunnerInfo op_runner_info{prim, device_target_, input_values, input_masks, {}, nullptr};
    VectorRef outputs;
    runtime::PyBoostOpExecute::GetInstance().RunOpDeprecated(&op_runner_info, &outputs);
    auto real_outputs = common::AnfAlgo::TransformVectorRefToMultiValue(outputs);
    bool is_multi_output;
    if (op_runner_info.output_abs != nullptr) {
      is_multi_output = op_runner_info.output_abs->isa<abstract::AbstractSequence>();
    } else {
      auto op = ops::GetOpDef(prim->name());
      MS_EXCEPTION_IF_NULL(op);
      is_multi_output = ops::IsTupleOutput(op);
    }
    ValuePtr value_result;
    if (real_outputs.size() == kSizeOne && !is_multi_output) {
      value_result = real_outputs[kIndex0];
    } else {
      value_result = std::make_shared<ValueTuple>(std::move(real_outputs));
    }
    auto result = std::make_shared<expander::FuncNode>(value_result, InputType::kOpOutput, inputs[0]->emitter());
    return result;
}

ValuePtr NativeFunc::ConvertNode2Value(const NodePtr &node) {
    if (!node->Value()->isa<None>()) {
      return node->Value();
    }
    const auto abs = node->abstract();
    const auto func_impl = node->emitter();
    if (node->base_shape() != nullptr && node->type() != nullptr) {
      auto tensor_dtype = node->type()->cast<TensorTypePtr>();
      MS_EXCEPTION_IF_NULL(tensor_dtype);
      auto dtype = tensor_dtype->element();
      auto shape = PyNativeAlgo::Common::BuildShape(node->base_shape());
      auto zero_node = Zeros(func_impl->NewFuncNode(MakeValue(shape), InputType::kConstant), func_impl->NewFuncNode(MakeValue(static_cast<int64_t>(dtype->type_id())), InputType::kConstant));
      return zero_node->Value();
    }
    return node->Value();
}

${function_body}
}
}

