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

#include "plugin/device/ascend/kernel/pyboost/customize/conv_2d_grad.h"
#include <memory>
#include <algorithm>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "ops/ops_func_impl/conv_2d.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
constexpr size_t kShapeSize = 4;

void Conv2DGradAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &dout_tensor,
                               const TensorPtr &input_tensor, const TensorPtr &weight_tensor,
                               const std::optional<TensorPtr> &bias_tensor, const Int64ImmPtr &out_channel,
                               const ValueTuplePtr &kernel_size, const Int64ImmPtr &mode, const Int64ImmPtr &pad_mode,
                               const ValueTuplePtr &pad, const ValueTuplePtr &stride, const ValueTuplePtr &dilation,
                               const Int64ImmPtr &groups, const Int64ImmPtr &data_format,
                               const ValueTuplePtr &output_mask) {
  OpRunner::InferOpOutput(op, dout_tensor, input_tensor, weight_tensor, bias_tensor, out_channel, kernel_size, mode,
                          pad_mode, pad, stride, dilation, groups, data_format, output_mask);

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), dout_tensor, input_tensor, weight_tensor,
                                bias_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, dout_tensor, input_tensor, weight_tensor, bias_tensor, kernel_size, pad_mode, pad, stride, dilation, groups,
     data_format, output_mask]() {
      MS_LOG(DEBUG) << "Run device task Conv2dGrad start";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), dout_tensor, input_tensor, weight_tensor, bias_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());

      // Convert ValueTuple to std::vector
      const auto &kernel_size_vector = ConvertValueTupleToVector<int64_t>(kernel_size);
      const auto &stride_vector = ConvertValueTupleToVector<int64_t>(stride);
      const auto &padding_vector = ConvertValueTupleToVector<int64_t>(pad);
      const auto &dilation_vector = ConvertValueTupleToVector<int64_t>(dilation);
      const auto &output_mask_vec = ConvertValueTupleToVector<int64_t>(output_mask);

      auto pad_mode_imm = GetValue<int64_t>(pad_mode);
      auto data_format_imm = GetValue<int64_t>(data_format);

      const std::vector<int64_t> &pad_list_vec =
        ops::GetConv2DPadList(input_tensor->shape(), kernel_size_vector, stride_vector, dilation_vector, padding_vector,
                              pad_mode_imm, static_cast<Format>(data_format_imm));

      auto groups_imm = GetValue<int64_t>(groups);

      const auto &dout_shape = dout_tensor->shape();
      if (dout_shape.size() != kShapeSize) {
        MS_LOG(EXCEPTION) << "dout_shape must be 4, but got:" << dout_shape;
      }

      const size_t c_axis = 1;
      // Only `NCHW` support in Ascend, so the index of `C` is 1.
      std::vector<int64_t> bias_size = {dout_shape[c_axis]};
      std::vector<uint8_t> output_mask_u8_vec;
      std::transform(output_mask_vec.begin(), output_mask_vec.end(), std::back_inserter(output_mask_u8_vec),
                     [](const int64_t &value) { return static_cast<uint8_t>(value); });
      auto transposed = false;
      std::vector<int64_t> output_padding = {0, 0};
      auto cube_math_type = GetCubeMathType();
      LAUNCH_ACLNN(aclnnConvolutionBackward, device_context, op->stream_id(), dout_tensor, input_tensor, weight_tensor,
                   bias_size, stride_vector, pad_list_vec, dilation_vector, transposed, output_padding, groups_imm,
                   output_mask_u8_vec, cube_math_type, outputs[0], outputs[1], outputs[2]);
      MS_LOG(DEBUG) << "Run device task Conv2dGrad end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
