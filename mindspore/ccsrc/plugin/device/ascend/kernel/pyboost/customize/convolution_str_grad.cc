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

#include "plugin/device/ascend/kernel/pyboost/customize/convolution_str_grad.h"
#include <memory>
#include <algorithm>
#include "plugin/device/ascend/kernel/pyboost/auto_generate/constant_pad_nd.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr, tensor::BaseTensorPtr> ConvolutionStrGradAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &dout_tensor, const BaseTensorPtr &input_tensor,
  const BaseTensorPtr &weight_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const ValueTuplePtr &stride,
  const Int64ImmPtr &padding_enum, const ValueTuplePtr &dilation, const BoolImmPtr &transposed,
  const ValueTuplePtr &output_padding, const Int64ImmPtr &group, const ValueTuplePtr &output_mask) {
  OpRunner::InferOpOutput(op, dout_tensor, input_tensor, weight_tensor, bias_tensor, stride, padding_enum, dilation, transposed,
                          output_padding, group, output_mask);
  // Convert ValueTuple to std::vector
  std::vector<int64_t> stride_vector = ConvertValueTupleToVector<int64_t>(stride);
  std::vector<int64_t> dilation_vector = ConvertValueTupleToVector<int64_t>(dilation);
  std::vector<int64_t> output_padding_vector = ConvertValueTupleToVector<int64_t>(output_padding);
  std::vector<int64_t> output_mask_vector = ConvertValueTupleToVector<int64_t>(output_mask);
  std::vector<uint8_t> output_mask_u8_vec;
  std::transform(output_mask_vector.begin(), output_mask_vector.end(), std::back_inserter(output_mask_u8_vec),
                 [](const int64_t &value) { return static_cast<uint8_t>(value); });
  // Convert ValuePtr to c++ scalar
  auto transposed_imm = GetValue<bool>(transposed);
  auto group_imm = GetValue<int64_t>(group);
  auto padding_enum_imm = GetValue<int64_t>(padding_enum);

  BaseTensorPtr input_tensor_new = input_tensor;
  std::vector<int64_t> pad_vector = {0, 0};
  if (padding_enum_imm == PadMode::SAME) {
    pad_vector = {0, 0};

    auto k = weight_tensor->data().ndim();
    auto dim = static_cast<size_t>(k - 2);
    auto weight_sizes = weight_tensor->shape();
    auto input_sizes = input_tensor->shape();

    std::vector<int64_t> padding_l;
    std::vector<int64_t> padding_r;
    bool symmetric_padding = true;
    for (size_t i = 0; i < dim; ++i) {
        auto stride = stride_vector.size() == 1 ? stride_vector[0] : stride_vector[i];
        auto dilation = dilation_vector.size() == 1 ? dilation_vector[0] : dilation_vector[i];
        auto inputSize = input_sizes[i + 2];
        auto kernelSize = weight_sizes[i + 2];
        auto total_padding = dilation * (kernelSize - 1);
        if (stride > 2 && (total_padding % 2 == 1)) {
          auto wiggle_room = inputSize % stride - 1;
          if (wiggle_room > 0) {
            --total_padding;
          }
        }
        auto left = total_padding / 2;
        auto right = total_padding - left;

        padding_l.push_back(left);
        padding_r.push_back(right);
        if (left != right) {
          symmetric_padding = false;
        }
    }
    if (symmetric_padding) {
        pad_vector = padding_l;
    } else {
      std::vector<ValuePtr> pad_nd(2 * dim, std::make_shared<Int64Imm>(0));
      for (size_t i = 0; i < dim; ++i) {
          // Apply padding by the difference, leaving only a symmetric padding
          auto delta_pad = padding_r[i] - padding_l[i];
          auto pad_idx = 2 * (dim - 1 - i);  // F.pad goes from last dim to first
          if (delta_pad > 0) {
            pad_nd[pad_idx + 1] = std::make_shared<Int64Imm>(delta_pad);
          } else {
            pad_nd[pad_idx] = std::make_shared<Int64Imm>(delta_pad);
            padding_l[i] = padding_r[i];
          }
      }

      auto zero = std::make_shared<Int64Imm>(0);
      auto device_context = op->device_context();
      const auto &device_name = device_context->device_context_key_.device_name_;
      auto constant_pad_nd_op = CREATE_PYBOOST_OP(ConstantPadND, device_name);
      input_tensor_new = constant_pad_nd_op->Call(input_tensor, std::make_shared<ValueTuple>(pad_nd), zero);
      
      // auto output_padding(static_cast<size_t>(dim));
      pad_vector = padding_l;
    }
  } else if (padding_enum_imm == PadMode::VALID) {
    pad_vector = {0, 0};
  } else {
    MS_LOG(EXCEPTION) << "Input padding string must be one of {'same', 'valid'}";
  }

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), dout_tensor, input_tensor_new, weight_tensor,
                                bias_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, dout_tensor, input_tensor_new, weight_tensor, bias_tensor, pad_vector, stride_vector, dilation_vector,
     transposed_imm, output_padding_vector, group_imm, output_mask_u8_vec]() {
      MS_LOG(DEBUG) << "Run device task ConvolutionStrGrad end";
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(op->device_context(), dout_tensor, input_tensor_new, weight_tensor, bias_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());

      const auto &dout_shape = dout_tensor->shape();
      const size_t dout_dims = 4;
      if (dout_shape.size() != dout_dims) {
        MS_LOG(EXCEPTION) << "dout_shape must be 4, but got:" << dout_shape;
      }

      const size_t c_axis = 1;
      // Only `NCHW` support in Ascend, so the index of `C` is 1.
      std::vector<int64_t> bias_size = {dout_shape[c_axis]};
      LAUNCH_ACLNN(aclnnConvolutionBackward, device_context, op->stream_id(), dout_tensor, input_tensor_new, weight_tensor,
                   bias_size, stride_vector, pad_vector, dilation_vector, transposed_imm, output_padding_vector,
                   group_imm, output_mask_u8_vec, GetCubeMathType(), outputs[0], outputs[1], outputs[kIndex2]);
      MS_LOG(DEBUG) << "Run device task ConvolutionStrGrad end";
    }));
  return std::make_tuple(op->output(0), op->output(1), op->output(kIndex2));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
