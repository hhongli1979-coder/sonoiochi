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
#include "plugin/device/ascend/kernel/opapi/aclnn/convolution_str_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

void ConvolutionStrAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &outputs) {
  KernelTensor input_tensor = transform::ConvertKernelTensor<KernelTensor *>(inputs[kIndex0]);
  // std::vector<KernelTensor *> weight_tensor(inputs.begin(), last_element);
  KernelTensor weight_tensor = transform::ConvertKernelTensor<KernelTensor *>(inputs[kIndex1]);

  stride_ = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex3]);
  padding_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex4]);
  dilation_ = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex5]);
  transposed_ = transform::ConvertKernelTensor<bool>(inputs[kIndex6]);
  output_padding_ = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex7]);
  groups_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex8]);

  input_new_ = inputs[kIndex0];
  if (padding_ == PadMode::SAME) {
    pad_vector_ = {0, 0};

    auto k = weight_tensor->data().ndim();
    auto dim = static_cast<size_t>(k - 2);
    auto weight_sizes = weight_tensor->shape();
    auto input_sizes = input_tensor->shape();

    std::vector<int64_t> padding_l;
    std::vector<int64_t> padding_r;
    bool symmetric_padding = true;
    for (size_t i = 0; i < dim; ++i) {
        auto stride = stride_.size() == 1 ? stride_[0] : stride_[i];
        auto dilation = dilation_.size() == 1 ? dilation_[0] : dilation_[i];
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
        pad_vector_ = padding_l;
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
      input_new_ = constant_pad_nd_op->Call(inputs[kIndex0], std::make_shared<ValueTuple>(pad_nd), zero); //注意是否可用
      
      // auto output_padding(static_cast<size_t>(dim));
      pad_vector_ = padding_l;
    }
  } else if (padding_ == PadMode::VALID) {
    pad_vector_ = {0, 0};
  } else {
    MS_LOG(EXCEPTION) << "Input padding string must be one of {'same', 'valid'}";
  }

  GetWorkspaceForResize(input_new_, inputs[kIndex1], inputs[kIndex2], stride_, pad_vector_, dilation_, transposed_,
                        output_padding_, groups_, outputs[kIndex0], OpApiUtil::GetCubeMathType());
}

bool ConvolutionStrAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                               const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, input_new_, inputs[kIndex1], inputs[kIndex2], stride_,
                                      pad_vector_, dilation_, transposed_, output_padding_, groups_, outputs[kIndex0],
                                      OpApiUtil::GetCubeMathType()));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(ConvolutionStr, ConvolutionStrAscend);
}  // namespace kernel
}  // namespace mindspore
