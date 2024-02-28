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

#include "plugin/device/ascend/kernel/pyboost/customize/conv_2d.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
// tensor::TensorPtr Conv2DAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
//                                         const TensorPtr &weight_tensor, const Int64ImmPtr &out_channel,
//                                         const ValueTuplePtr &kernel_size, const Int64ImmPtr &mode,
//                                         const Int64ImmPtr &pad_mode, const ValueTuplePtr &pad,
//                                         const ValueTuplePtr &stride, const ValueTuplePtr &dilation,
//                                         const Int64ImmPtr &group, const Int64ImmPtr &data_format,
//                                         const std::optional<TensorPtr> &bias_tensor) {
tensor::TensorPtr Conv2DAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
                                        const TensorPtr &weight_tensor, const TensorPtr &bias_tensor,
                                        const Int64ImmPtr &out_channel, const ValueTuplePtr &kernel_size,
                                        const Int64ImmPtr &mode, const Int64ImmPtr &pad_mode, const ValueTuplePtr &pad,
                                        const ValueTuplePtr &stride, const ValueTuplePtr &dilation,
                                        const Int64ImmPtr &group, const Int64ImmPtr &data_format) {
  OpRunner::InferOpOutput(op, x_tensor, weight_tensor, out_channel, kernel_size, mode, pad_mode, pad, stride, dilation,
                          group, data_format, bias_tensor);

  PyBoostUtils::PrepareOpInputs(op->device_context(), x_tensor, weight_tensor, bias_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->outputs());

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, x_tensor, weight_tensor, stride, dilation, group, bias_tensor]() {
      MS_LOG(DEBUG) << "Run device task Conv2d start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), x_tensor, weight_tensor, bias_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());

      const auto &stride_vector = ConvertValueTupleToVector<int64_t>(stride);
      const auto &pad_list_value = op->primitive()->GetAttr("pad_list");
      const auto &pad_list_vec = GetValue<std::vector<int64_t>>(pad_list_value);
      const auto &dilation_vector = ConvertValueTupleToVector<int64_t>(dilation);
      auto groups_imm = GetValue<int64_t>(group);
      std::vector<int64_t> output_padding = {0, 0};
      auto stream_ptr = device_context->device_res_manager_->GetStream(op->stream_id());
      if (outputs.empty()) {
        MS_LOG(EXCEPTION) << "outputs is empty";
        return;
      }
      auto cube_math_type = GetCubeMathType();
      LAUNCH_ACLNN(aclnnConvolution, device_context, stream_ptr, x_tensor, weight_tensor, bias_tensor, stride_vector,
                   pad_list_vec, dilation_vector, false, output_padding, groups_imm, outputs[0], cube_math_type);
      MS_LOG(DEBUG) << "Run device task Conv2d end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
