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

#include "mindspore/ccsrc/pyboost/customize/reshape_simple.h"
#include "mindspore/ccsrc/pyboost/customize/reshape.h"
#include <string>
#include <vector>
#include "mindspore/ops/view/view_strides_calc.h"
#include "mindspore/ops/view/reshape_strides_calc.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/pyboost/auto_generate/copy.h"
#include "mindspore/ccsrc/pyboost/auto_generate/view.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr ReshapeSimpleCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                             const std::vector<int64_t> &shape) {
  auto old_storage_info = input_tensor->storage_info();
  // Uncontiguous
  if (old_storage_info != nullptr && !old_storage_info->is_contiguous) {
    auto storage_info_list = ops::ReshapeSimpleUncontiguousCalc(input_tensor, shape);
    if (!storage_info_list.empty()) {
      MS_LOG(DEBUG) << "ReshapeAscendCustomize View Uncontiguous Reshape Call start";
      tensor::BaseTensorPtrList outputs;
      PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
      PyBoostUtils::CreateOutputTensor(op->device_context(), input_tensor, storage_info_list, &outputs);

      op->set_outputs(outputs);
      PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor]() {
        MS_LOG(DEBUG) << "ReshapeAscendCustomize View device task Uncontiguous Reshape start";
        auto device_context = op->device_context();
        PyBoostUtils::MallocOpInputs(device_context, input_tensor);
        MS_LOG(DEBUG) << "ReshapeAscendCustomize View device task Uncontiguous Reshape end";
      }));
      op->CreateOutputSimpleInfo();
      MS_LOG(DEBUG) << "View Uncontiguous Reshape Call end";
      return op->output(0);
    }
  }
  // Contiguous

  if (old_storage_info == nullptr || old_storage_info->is_contiguous) {
    MS_LOG(INFO) << "ReshapeSimpleCustomize View Reshape Call start by view";
    // Tensor is contiguous, reshape by view
    auto storage_info_list = ops::ViewCalcImpl(input_tensor, shape);
    if (!storage_info_list.empty()) {
      tensor::BaseTensorPtrList outputs;
      // Create device address for input tensors
      PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
      PyBoostUtils::CreateOutputTensor(op->device_context(), input_tensor, storage_info_list, &outputs);
      // Async
      PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor]() {
        MS_LOG(DEBUG) << "View device task View start";
        auto device_context = op->device_context();
        PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
        MS_LOG(DEBUG) << "View device task View end";
      }));
      op->set_outputs(outputs);
    } else {
      MS_LOG_EXCEPTION << "View unsupported:" << op->primitive()->name() << " or input ERROR";
    }
  } else {
    MS_LOG(DEBUG) << "ReshapeSimpleCustomize View Reshape Call start by view, need call copy first";
    // Tensor is not contiguous, need call copy first
    auto copy_op = CREATE_PYBOOST_OP(Copy, op->device_context()->device_context_key_.device_name_);
    copy_op->set_stream_id(op->stream_id());
    const auto copy_tensor = copy_op->Call(input_tensor);
    auto storage_info_list = ops::ViewCalcImpl(copy_tensor, shape);
    if (!storage_info_list.empty()) {
      tensor::BaseTensorPtrList outputs;
      // Create device address for input tensors
      PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), copy_tensor);
      PyBoostUtils::CreateOutputTensor(op->device_context(), copy_tensor, storage_info_list, &outputs);
      // Async
      PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, copy_tensor]() {
        MS_LOG(DEBUG) << "View device task View start";
        auto device_context = op->device_context();
        PyBoostUtils::MallocOpInputsForView(device_context, copy_tensor);
        MS_LOG(DEBUG) << "View device task View end";
      }));
      op->set_outputs(outputs);
    } else {
      MS_LOG_EXCEPTION << "View unsupported:" << op->primitive()->name() << " or input ERROR";
    }
  }
  op->CreateOutputSimpleInfo();
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
