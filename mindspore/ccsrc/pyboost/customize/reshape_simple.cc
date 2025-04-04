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
tensor::BaseTensorPtr ReshapeSimpleCustomize(const DeviceContext *device_context, const size_t &stream_id,
                                             const BaseTensorPtr &input_tensor, const std::vector<int64_t> &shape) {
  auto old_storage_info = input_tensor->storage_info();
  // Uncontiguous
  if (old_storage_info != nullptr && !old_storage_info->is_contiguous) {
    auto storage_info_list = ops::ReshapeSimpleUncontiguousCalc(input_tensor, shape);
    if (!storage_info_list.empty()) {
      MS_LOG(DEBUG) << "View Uncontiguous Reshape Call start";
      tensor::BaseTensorPtrList outputs;
      PyBoostUtils::PrepareOpInputs(device_context, stream_id, input_tensor);
      PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info_list, &outputs);
      PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([device_context, input_tensor]() {
        MS_LOG(DEBUG) << "View device task Uncontiguous Reshape start";
        PyBoostUtils::MallocOpInputs(device_context, input_tensor);
        MS_LOG(DEBUG) << "View device task Uncontiguous Reshape end";
      }));
      MS_LOG(DEBUG) << "View Uncontiguous Reshape Call end";
      return outputs[0];
    }
  }
  // Contiguous
  MS_LOG(DEBUG) << "View View Call start";
  auto storage_info_list = ops::ViewCalcImplWithoutStorageInfo(input_tensor, shape);
  if (!storage_info_list.empty()) {
    // Create device address for input tensors
    tensor::BaseTensorPtrList outputs;
    PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info_list[0], &outputs);

    // auto addr = input_tensor->device_address();
    // if (addr != nullptr) {
    //   PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info_list, &outputs);
    // } else {
    //   PyBoostUtils::PrepareOpInputs(device_context, stream_id, input_tensor);
    //   PyBoostUtils::CreateOutputTensor(device_context, input_tensor, storage_info_list, &outputs);
    //   // Async
    //   PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([device_context, input_tensor]() {
    //     MS_LOG(DEBUG) << "View device task View start";
    //     PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
    //     MS_LOG(DEBUG) << "View device task View end";
    //   }));
    // }
    MS_LOG(DEBUG) << "View View Call end";
    return outputs[0];
  } else {
    MS_LOG_EXCEPTION << "View unsupported: Reshape_Simple or input ERROR";
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
