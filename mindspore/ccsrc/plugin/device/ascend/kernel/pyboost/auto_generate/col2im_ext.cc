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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/col2im_ext.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr Col2ImExtAscend::Call(const BaseTensorPtr &input_tensor, const ValueTuplePtr &output_size, const ValueTuplePtr &kernel_size, const ValueTuplePtr &dilation, const ValueTuplePtr &padding, const ValueTuplePtr &stride) {
  MS_LOG(DEBUG) << op_name() << " call start";
  InferOutput(input_tensor, output_size, kernel_size, dilation, padding, stride);
  // ValueTuple to std::vector
  // ValueTuple to std::vector
  std::vector<int64_t> output_size_vector = ConvertValueTupleToVector<int64_t>(output_size);
  std::vector<int64_t> kernel_size_vector = ConvertValueTupleToVector<int64_t>(kernel_size);
  std::vector<int64_t> dilation_vector = ConvertValueTupleToVector<int64_t>(dilation);
  std::vector<int64_t> padding_vector = ConvertValueTupleToVector<int64_t>(padding);
  std::vector<int64_t> stride_vector = ConvertValueTupleToVector<int64_t>(stride);
  // Convert ValuePtr to c++ scalar
  
  
  auto op = get_op();
  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
  
  
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
  ProfileMemoryInfo();
  
  // Async
  PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, input_tensor, output_size_vector, kernel_size_vector, dilation_vector, padding_vector, stride_vector]() {
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
  
      LAUNCH_ACLNN(aclnnIm2colBackward, device_context, op->stream_id(), input_tensor, output_size_vector, kernel_size_vector, dilation_vector, padding_vector, stride_vector, outputs[0]);
      MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
    }
  )
  );
  return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, Col2ImExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
