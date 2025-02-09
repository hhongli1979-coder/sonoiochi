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
#include "include/common/utils/tensor_py.h"
#include "pipeline/pynative/pynative_execute.h"
#include "pipeline/pynative/pynative_utils.h"
#include "pipeline/pynative/grad/function.h"
#include "pipeline/pynative/grad/grad_utils.h"

namespace mindspore::pynative::autograd {
void PrepareForForward() {
  auto pynative_executor = PyNativeExecutor::GetInstance();
  MS_EXCEPTION_IF_NULL(pynative_executor);
  kernel::pyboost::OpStatus status{false, false, pynative_executor->grad_executor()->custom_bprop_cell_count(),
                                   pynative_executor->forward_executor()->device_target()};
  kernel::pyboost::OpRunStatus::Get().set_run_info(std::move(status));
  runtime::Pipeline::Get().WaitBpropStage();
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

bool CppFunctionContext::NeedsInputGrad(size_t output_edge_index) const {
  const auto node = node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  const auto edge_list = node->next_edges();
  MS_EXCEPTION_IF_CHECK_FAIL(output_edge_index < edge_list.size(), "output edge index out of range");
  const auto &edge = edge_list[output_edge_index];
  return edge.is_defined() ? edge.variable->is_need_grad() : false;
}

bool CppFunctionContext::NeedGrad(const BaseTensorPtr &tensor) { return PyNativeAlgo::AutoGradUtil::NeedGrad(tensor); }

void CppFunctionDoGrad(CppFunctionContext *context, BaseTensorPtrList &inputs, BaseTensorPtrList &outputs) {
  auto node = context->node_.lock();
  MS_EXCEPTION_IF_NULL(node);
  const auto function_name = node->name();
  auto pynative_executor = PyNativeExecutor::GetInstance();
  MS_EXCEPTION_IF_NULL(pynative_executor);
  if (pynative_executor->grad_executor()->RequiresGrad()) {
    bool all_no_grad = true;
    for (size_t i = 0; i < inputs.size(); ++i) {
      bool is_need_grad = PyNativeAlgo::AutoGradUtil::NeedGrad(inputs[i]);
      all_no_grad &= !is_need_grad;
      MS_LOG(DEBUG) << "the " << std::to_string(i) << " std position of " << function_name
                    << " input is_need_grad: " << is_need_grad;
    }
    if (all_no_grad) {
      MS_LOG(DEBUG) << "All input of " << function_name << " not need grad";
    } else {
      MS_LOG(DEBUG) << function_name << " begin build grad graph";
      pynative_executor->grad_executor()->top_cell()->auto_grad_cell_ptr()->CallCPPFunctionBprop(
        inputs, outputs, node, context->non_differentiable_, context->dirty_inputs_);
    }
  } else {
    MS_LOG(DEBUG) << function_name << " run in no grad mode";
  }

  // release resource
  context->non_differentiable_.clear();
  context->dirty_inputs_.clear();
}

BaseTensorPtrList GradPreProcess(const ValuePtrList &grads, bool materialize_grads) {
  return PyNativeAlgo::DataConvert::ValueListToTensorList(grads);
}

ValuePtrList GradPostProcess(const BaseTensorPtrList &outputs, std::vector<bool> is_tensor_input,
                             const std::string &function_name) {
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
      outputs[i]->set_need_pipeline_sync(true);
      result.emplace_back(outputs[i]);
    }
  }
  return PyNativeAlgo::DataConvert::TensorListToValueList(result);
}

bool CheckTensor(const py::handle &src) {
  auto src_type = py::type::of(src);
  return (src_type == py_tensor_class || src_type == py_parameter_class);
}

bool CheckStubTensor(const py::handle &src) { return py::type::of(src) == py_stub_tensor_class; }

}  // namespace mindspore::pynative::autograd

namespace pybind11::detail {
bool type_caster<mindspore::tensor::BaseTensorPtr>::load(handle src, bool) {
  if (mindspore::pynative::autograd::CheckTensor(src)) {
    const auto tensor_py = py::cast<mindspore::tensor::TensorPyPtr>(src);
    value = tensor_py->GetBaseTensor();
    return true;
  }
  if (mindspore::pynative::autograd::CheckStubTensor(src)) {
    gil_scoped_acquire gil;
    value = mindspore::StubNodeToTensorInner(src);
    return true;
  }
  return false;
}

handle type_caster<mindspore::tensor::BaseTensorPtr>::cast(const mindspore::tensor::BaseTensorPtr &src,
                                                           return_value_policy, handle) {
  gil_scoped_acquire gil;
  auto tensor_py = std::make_shared<mindspore::tensor::TensorPy>(std::make_shared<mindspore::tensor::Tensor>(*src));
  auto obj = py::cast(tensor_py);
  return mindspore::pynative::py_tensor_class(obj).release();
}
}  // namespace pybind11::detail
