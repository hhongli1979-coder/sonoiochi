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
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "ops/ops_func_impl/conv_2d.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

tensor::TensorPtr Conv2DAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                                        const TensorPtr &weight_tensor, const std::optional<TensorPtr> &bias_tensor,
                                        const Int64ImmPtr &out_channel, const ValueTuplePtr &kernel_size,
                                        const Int64ImmPtr &mode, const Int64ImmPtr &pad_mode, const ValueTuplePtr &pad,
                                        const ValueTuplePtr &stride, const ValueTuplePtr &dilation,
                                        const Int64ImmPtr &groups, const Int64ImmPtr &data_format) {
  OpRunner::InferOpOutput(op, input_tensor, weight_tensor, bias_tensor, out_channel, kernel_size, mode, pad_mode, pad,
                          stride, dilation, groups, data_format);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor, weight_tensor, bias_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, weight_tensor, bias_tensor, kernel_size, pad_mode,
                                                  pad, stride, dilation, groups, data_format]() {
      MS_LOG(DEBUG) << "Run device task Conv2d start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor, weight_tensor, bias_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());

      // Calc Padding
      const auto &kernel_size_vector = ConvertValueTupleToVector<int64_t>(kernel_size);
      const auto &stride_vector = ConvertValueTupleToVector<int64_t>(stride);
      const auto &padding_vector = ConvertValueTupleToVector<int64_t>(pad);
      const auto &dilation_vector = ConvertValueTupleToVector<int64_t>(dilation);
      auto pad_mode_imm = GetValue<int64_t>(pad_mode);
      auto data_format_imm = GetValue<int64_t>(data_format);

      const std::vector<int64_t> &pad_list_vec =
        ops::GetConv2DPadList(input_tensor->shape(), kernel_size_vector, stride_vector, dilation_vector, padding_vector,
                              pad_mode_imm, static_cast<Format>(data_format_imm));

      // Convert ValuePtr to c++ scalar
      auto groups_imm = GetValue<int64_t>(groups);

      auto transposed = false;
      std::vector<int64_t> output_padding = {0, 0};

      auto cube_math_type = GetCubeMathType();
      LAUNCH_ACLNN(aclnnConvolution, device_context, op->stream_id(), input_tensor, weight_tensor, bias_tensor,
                   stride_vector, pad_list_vec, dilation_vector, transposed, output_padding, groups_imm, outputs[0],
                   cube_math_type);
      MS_LOG(DEBUG) << "Run device task Conv2d end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
