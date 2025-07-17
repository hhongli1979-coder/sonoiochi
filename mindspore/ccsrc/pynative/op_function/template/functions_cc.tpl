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

#include <string>
#include "utils/ms_utils.h"
#include "mindspore/ccsrc/pyboost/functions/base.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_reg.h"
#include "mindspore/ccsrc/pyboost/functions/auto_grad_guard.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"
#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "op_def/auto_generate/gen_ops_def.h"
#include "mindspore/ccsrc/pynative/base.h"
#include "mindspore/ccsrc/pynative/grad/grad_utils.h"
#include "mindspore/ccsrc/pynative/pynative_utils.h"
#include "mindspore/ops/view/reshape_strides_calc.h"
#include "mindspore/ops/view/expand_dims_strides_calc.h"
#include "mindspore/ccsrc/pynative/grad/function/func_grad.h"

${ops_inc}
${pyboost_op_header_include}

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
inline const std::string &GetDeviceTarget() { return OpRunStatus::Get().device_target(); }

using TensorPtr = std::shared_ptr<tensor::Tensor>;

CloneFunc inplace_clone_func{nullptr};
}

void RegisterCloneFunc(const CloneFunc &clone_func) {
  inplace_clone_func = clone_func;
}

const CloneFunc& GetCloneFunc() {
  if (inplace_clone_func == nullptr) {
    MS_LOG(EXCEPTION) << "Clone func not register!";
  }
  return inplace_clone_func;
}

${op_call_with_grad}

namespace {
inline mindspore::tensor::TensorPtr reshape_inner(const mindspore::tensor::TensorPtr &input_tensor,
                                                  const std::vector<int64_t> &shape) {
  auto storage_info = ops::ReshapeTorchCalc(input_tensor, shape);
  const auto &device_target = GetDeviceTarget();
  if (storage_info) {
    MS_LOG(DEBUG) << "View contiguous Reshape Call start";
    tensor::TensorPtrList outputs;
    // device info
    const auto &device_context = runtime::OpRunner::GetDeviceContext(device_target);
    auto cur_stream_id = PyBoostUtils::cur_stream_id();

    PyBoostUtils::PrepareOpInputs(device_context, cur_stream_id, input_tensor); 
    PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info, &outputs);
    // Async
    PyBoostUtils::DispatchRun(
      std::make_shared<runtime::PyBoostDeviceTask>(
        [input_tensor, device_context](){
          MS_LOG(DEBUG) << "View device task Reshape start";
          PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
          MS_LOG(DEBUG) << "View device task Reshape end";
        }
      )
    );
    pynative::autograd::DoViewGrad(input_tensor, outputs[0]);
    MS_LOG(DEBUG) << "View contiguous Reshape Call end";
    return outputs[0];
  }
  const auto contig_tensor = contiguous(input_tensor);
  const auto view_op = CREATE_PYBOOST_OP(View, device_target);
  auto output = view_op->Call(contig_tensor, shape);
  pynative::autograd::DoViewGrad(contig_tensor, output, false);
  return output;
}

inline mindspore::tensor::TensorPtr expand_dims_inner(const mindspore::tensor::TensorPtr &input_tensor,
                                                      const int64_t &axis) {
  auto storage_info = ops::ExpandDimsBasicTypeCalc(input_tensor, axis);
  if (storage_info) {
    MS_LOG(DEBUG) << "View Uncontiguous Reshape Call start";
    tensor::TensorPtrList outputs;
    // device info
    const auto &device_target = GetDeviceTarget();
    const auto &device_context = runtime::OpRunner::GetDeviceContext(device_target);
    auto cur_stream_id = PyBoostUtils::cur_stream_id();

    PyBoostUtils::PrepareOpInputs(device_context, cur_stream_id, input_tensor); 
    PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info, &outputs);
    // Async
    PyBoostUtils::DispatchRun(
      std::make_shared<runtime::PyBoostDeviceTask>(
        [input_tensor, device_context](){
          MS_LOG(DEBUG) << "View device task ExpandDims start";
          PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
          MS_LOG(DEBUG) << "View device task ExpandDims end";
        }
      )
    );

    MS_LOG(DEBUG) << "View Uncontiguous Reshape Call end";
    return outputs[0];
  } else {
    MS_LOG(EXCEPTION) << "For ExpandDims, view failed.";
  }
}
}  // namespace

mindspore::tensor::TensorPtr reshape(const mindspore::tensor::TensorPtr &input, const std::vector<int64_t> &shape) {
  MS_LOG(DEBUG) << "In reshape functions";

  auto output = reshape_inner(input, shape);

  MS_LOG(DEBUG) << "Out reshape functions";
  return output;
}

mindspore::tensor::TensorPtr expand_dims(const mindspore::tensor::TensorPtr &input_x, const int64_t &axis) {
  MS_LOG(DEBUG) << "In expand_dims functions";

  auto output = expand_dims_inner(input_x, axis);

  static auto expand_dims_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().ExpandDimsGradFuncObj;
  expand_dims_grad_func(input_x, axis, output);

  MS_LOG(DEBUG) << "Out expand_dims functions";
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
