/**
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

#include "plugin/device/ascend/kernel/pyboost/customize/non_zero.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/customize/op_common.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "runtime/device/device_address_utils.h"
#include "kernel/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr NonZeroAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor, 
                                         const BoolImmPtr &as_tuple){
  MS_LOG(DEBUG) << "NonZero call start";
  OpRunner::InferOpOutput(op, input_tensor, as_tuple);

  auto device_context = op->device_context();

  // set address
  PyBoostUtils::PrepareOpInputs(device_context, op->stream_id(), input_tensor);
  auto input_tensor_size = input_tensor->data().size();
  auto input_tensor_dim = input_tensor->data().ndim();
  auto output_dtype_int64 = 8;
  auto real_output_tensor_size = LongToSize(input_tensor_size * input_tensor_dim * output_dtype_int64);
  runtime::DeviceAddressUtils::CreateOutputTensorAddress(device_context, op->stream_id(), op->outputs()[0], real_output_tensor_size);
  runtime::OpExecutor::GetInstance().WaitAll();
  
  // exec aclnnNonzero 
  MS_LOG(DEBUG) << "Run device task NonZero start";
  const auto &outputs = op->outputs();
  // Malloc for input tensors
  PyBoostUtils::MallocOpInputs(device_context, input_tensor);
  // Malloc for output tensors
  PyBoostUtils::MallocOpOutputs(device_context, outputs);
  auto all_acl_tensor = LAUNCH_ACLNN_SYNC(aclnnNonzero, device_context, op->stream_id(), input_tensor, outputs[0]);
  MS_LOG(DEBUG) << "Run device task NonZero end";

  // update shape
  MS_LOG(DEBUG) << "Run update output shape start";
  auto output_real_shape = transform::UpdateOutputShape(all_acl_tensor->get<1>());
  outputs[0]->set_shape(output_real_shape);
  // op->set_output_abs(OpRunner::ConvertAbstract(outputs[0]));
  op->set_output_abs(outputs[0]->ToAbstract());
  MS_LOG(DEBUG) << "Run update output shape end";

  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
