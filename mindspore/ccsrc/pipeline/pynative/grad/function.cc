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

#include "include/common/utils/convert_utils_py.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/grad/function.h"
#include "pipeline/pynative/grad/grad_utils.h"

namespace mindspore::pynative::autograd {

py::object ToPyObject(const BaseTensorPtr &tensor) { return CTensorToPyStubNodes(tensor); }

py::object ToPyObject(const BaseTensorPtrList &tensor_list) {
  auto value_list = PyNativeAlgo::DataConvert::TensorListToValueList(tensor_list);
  auto tensors = std::make_shared<ValueTuple>(value_list);
  return CTensorToPyStubNodes(tensors);
}

void SetRunInfo() {
  auto pynative_executor = PyNativeExecutor::GetInstance();
  kernel::pyboost::OpStatus status{false, pynative_executor->forward_executor()->is_jit_compiling(),
                                   pynative_executor->grad_executor()->custom_bprop_cell_count(),
                                   pynative_executor->forward_executor()->device_target()};
  kernel::pyboost::OpRunStatus::Get().set_run_info(std::move(status));
}

void CppFunctionContext::MarkDirty(const BaseTensorPtrList &inputs) {
  dirty_inputs_.clear();
  dirty_inputs_.reserve(inputs.size());
  for (const auto &input : inputs) {
    dirty_inputs_.insert(input);
  }
}

void CppFunctionContext::MarkNonDifferentiable(const BaseTensorPtrList &outputs) {
  non_differentiable_.clear();
  non_differentiable_.reserve(outputs.size());
  for (const auto &output : outputs) {
    non_differentiable_.insert(output);
  }
}

bool CppFunctionContext::NeedsInputGrad(size_t output_edge_index) const { return needs_input_grad_[output_edge_index]; }

void CppFunctionDoGrad(CppFunctionContext *context, BaseTensorPtrList &inputs, BaseTensorPtrList &outputs) {
  auto node = context->node_.lock();
  const auto function_name = node->name();

  if (PyNativeExecutor::GetInstance()->grad_executor()->RequiresGrad()) {
    bool all_no_grad = true;
    for (size_t i = 0; i < inputs.size(); ++i) {
      bool is_need_grad = PyNativeAlgo::AutoGradUtil::NeedGrad(inputs[i]);
      context->needs_input_grad_.emplace_back(is_need_grad);
      all_no_grad &= !is_need_grad;
      MS_LOG(DEBUG) << "the " << std::to_string(i) << " std position of " << function_name
                    << " input is_need_grad: " << is_need_grad;
    }
    if (all_no_grad) {
      MS_LOG(DEBUG) << "All input of " << function_name << " not need grad";
    } else {
      MS_LOG(DEBUG) << function_name << " begin build grad graph";
      PyNativeExecutor::GetInstance()->grad_executor()->CallCPPFunctionBprop(
        inputs, outputs, node, context->non_differentiable_, context->dirty_inputs_);
    }
  } else {
    MS_LOG(DEBUG) << function_name << " run in no grad mode";
  }

  // release resource
  context->non_differentiable_.clear();
  context->dirty_inputs_.clear();
}

BaseTensorPtrList GradPreProcess(const ValuePtrList &grads) {
  return PyNativeAlgo::DataConvert::ValueListToTensorList(grads);
}

ValuePtrList GradPostProcess(const BaseTensorPtrList &outputs, std::vector<bool> is_tensor_input,
                             bool materialize_grads, const std::string &function_name) {
  auto num_forward_inputs = is_tensor_input.size();
  auto num_grad_outputs = outputs.size();
  if (num_grad_outputs != num_forward_inputs) {
    std::string msg(function_name);
    msg += " returned an incorrect number of gradients (expected ";
    msg += std::to_string(num_forward_inputs) + ", got ";
    msg += std::to_string(num_grad_outputs) + ")";
    throw std::runtime_error(msg);
  }
  BaseTensorPtrList result;
  result.reserve(num_grad_outputs);
  for (size_t i = 0; i < num_grad_outputs; i++) {
    if (!is_tensor_input[i]) {
      if (outputs[i] != nullptr) {
        std::string msg(function_name);
        msg += " returned a gradient different that is defined at position ";
        msg += std::to_string(i + 1) + ", std the corresponding forward input was not a Tensor";
        throw std::runtime_error(msg);
      }
    } else {
      result.emplace_back(outputs[i]);
    }
  }
  return PyNativeAlgo::DataConvert::TensorListToValueList(result);
}

}  // namespace mindspore::pynative::autograd
