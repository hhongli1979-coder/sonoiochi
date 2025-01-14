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

#include "include/pyfunc/backward_func_handler.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "pipeline/jit/pi/auto_grad/native_backward_function.h"
#include "pipeline/pynative/pynative_utils.h"
#include "include/common/factory/func_factory.h"

namespace mindspore::pyfunc {
using Convert = pynative::PyNativeAlgo::DataConvert;
namespace {
ValuePtrList DoCallBackwardFunc(const std::string &prim_name, const ValuePtrList &inputs, const ValuePtr &out,
                                const ValuePtr &dout, const std::vector<size_t> &gradient_indexes) {
  auto prim = std::make_shared<Primitive>(prim_name);
  auto backward_func = pijit::grad::NativeBackwardFunc::GetInstance(prim);
  backward_func->SetGradientIndexes(gradient_indexes);
  auto result = backward_func->Run(inputs, out, dout);
  return result;
}

}  // namespace
std::vector<py::object> CallBackwardFunc(const py::object &prim_name, const py::list &inputs, const py::object &out,
                                         const py::object &dout, const std::vector<size_t> &gradient_indexes) {
  if (!py::isinstance<py::str>(prim_name)) {
    MS_LOG(EXCEPTION) << "Prim name should be string.";
  }
  auto prim_str = py::cast<std::string>(prim_name);
  auto conv_tensor_func = mindspore::common::FunctionFactory::GetConvTensorFunction(prim_str);
  if (!conv_tensor_func) {
    MS_LOG(EXCEPTION) << "Get conv tensor func failed, type name: " << prim_str;
  }
  auto inputs_value = conv_tensor_func(inputs);
  auto out_value = Convert::PyObjToValue(out);
  auto dout_value = Convert::PyObjToValue(dout);
  auto grad_values = DoCallBackwardFunc(prim_str, inputs_value, out_value, dout_value, gradient_indexes);
  std::vector<py::object> result;
  for (const auto &grad_value : grad_values) {
    auto value = Convert::ValueToPyObj(grad_value);
    result.emplace_back(value);
  }
  return result;
}

const mindspore::expander::bprop::BpropHandle *GetIRBuilder(const py::object &prim_name) {
  if (!py::isinstance<py::str>(prim_name)) {
    MS_LOG(EXCEPTION) << "Prim name should be string.";
  }
  auto prim_str = py::cast<std::string>(prim_name);
  auto handle = mindspore::expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim_str);
  if (handle == nullptr) {
    MS_LOG(WARNING) << "Bprop IRBuilder [" << prim_str << "] is not registered in bprop expander.";
  }
  return handle;
}

IOUseStatus GetIOUnusedIdx(const py::object &prim_name, std::vector<size_t> *input_index,
                           std::vector<size_t> *output_index) {
  IOUseStatus ret = NULL_IDX;
  if (!py::isinstance<py::str>(prim_name)) {
    MS_LOG(EXCEPTION) << "Prim name should be string.";
  }
  auto prim_str = py::cast<std::string>(prim_name);
  auto handle = mindspore::expander::bprop::BpropIRBuilderFactory::Instance().GetBuilder(prim_str);
  if (handle == nullptr) {
    MS_LOG(WARNING) << "Bprop IRBuilder [" << prim_str << "] is not registered in bprop expander.";
    return ret;
  }
  // input
  if (!handle->unused_inputs.empty()) {
    std::vector<size_t> tmp(handle->unused_inputs.size());
    std::copy(handle->unused_inputs.begin(), handle->unused_inputs.end(), tmp.begin());
    *input_index = tmp;
    ret = INPUT_IDX;
  }
  if (handle->obj_unused_inputs_.empty() || handle->obj_unused_inputs_[0] != UINT32_MAX) {
    *input_index = handle->obj_unused_inputs_;
    ret = INPUT_IDX;
  }
  // output
  if (handle->obj_unused_outputs_.empty() || handle->obj_unused_outputs_[0] != UINT32_MAX) {
    *output_index = handle->obj_unused_outputs_;
    ret = ret == INPUT_IDX ? IO_IDX : OUTPUT_IDX;
  }
  return ret;
}
}  // namespace mindspore::pyfunc
