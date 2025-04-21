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

#include "kernel/ascend/pyboost/customize/view_dtype.h"
#include <memory>
#include <algorithm>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr ViewDtypeAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                           const Int64ImmPtr &dtype) {
    // MS_LOG(DEBUG) << "View dtype Call start";
    // auto storage_info_list = ops::SliceCalc(primitive_, {input_tensor, begin, size});
    // if (!storage_info_list.empty()) {
    //   auto op = get_op();
    //   // Create device address for input tensors
    //   PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
    //   PyBoostUtils::CreateOutputTensor(device_context_, input_tensor, storage_info_list, &outputs_);
    //   ProfileTrackerTask();
    //   // Async
    //   PyBoostUtils::DispatchRun(
    //     std::make_shared<runtime::PyBoostDeviceTask>(
    //       [op, input_tensor](){
    //         MS_LOG(DEBUG) << "View device task dtype start";
    //         auto device_context = op->device_context();
    //         PyBoostUtils::MallocOpInputsForView(device_context, input_tensor);
    //         MS_LOG(DEBUG) << "View device task dtype end";
    //       }
    //     )
    //   );
    //   ProfileTrackerInput(input_tensor, begin, size);
    //   ProfileTrackerOutput(outputs_[0]);
    // } else {
    //   MS_LOG_EXCEPTION << "View unsupported:" << primitive_->name() <<" or input ERROR";
    // }
    // get_op()->CreateOutputSimpleInfo();
    // MS_LOG(DEBUG) << "View dtype Call end";
    // return outputs_[0];
  MS_LOG(WARNING) << "liuzihan debug pynative view";
  MS_LOG(DEBUG) << op->primitive()->name() << " Call start";
  OpRunner::InferOpOutput(op, input_tensor, dtype);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  op->set_outputs({input_tensor});
  MS_LOG(DEBUG) << op->primitive()->name() << " Call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
