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
#include "plugin/device/ascend/kernel/opapi/aclnn/conv_2d_grad_aclnn_kernel.h"
#include <utility>
#include <algorithm>
#include "ops/ops_func_impl/conv_2d.h"

namespace mindspore {
namespace kernel {
void Conv2DGradAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                const std::vector<KernelTensor *> &outputs) {
  stride_ = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex9]);
  dilation_ = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex10]);
  groups_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex11]);
  const auto &kernel_size_vector = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex5]);
  const auto &padding_vector = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex8]);
  auto pad_mode_imm = transform::ConvertKernelTensor<int64_t>(inputs[kIndex7]);
  padding_ = ops::GetConv2DPadList(inputs[kIndex1]->GetShape()->GetShapeVector(), kernel_size_vector, stride_,
                                   dilation_, padding_vector, pad_mode_imm, Format::NCHW);

  const auto &dout_shape = inputs[kIndex0]->GetShape()->GetShapeVector();
  bias_size_ = {dout_shape[1]};

  const auto &output_mask_vec = transform::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex13]);
  std::transform(output_mask_vec.begin(), output_mask_vec.end(), std::back_inserter(output_mask_),
                 [](const int64_t &value) { return static_cast<uint8_t>(value); });
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], bias_size_, stride_, padding_, dilation_,
                        transposed_, output_padding_, groups_, output_mask_, OpApiUtil::GetCubeMathType(),
                        outputs[kIndex0], outputs[kIndex1], outputs[kIndex2]);
}

bool Conv2DGradAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &workspace,
                                      const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], bias_size_,
                                      stride_, padding_, dilation_, transposed_, output_padding_, groups_, output_mask_,
                                      OpApiUtil::GetCubeMathType(), outputs[kIndex0], outputs[kIndex1],
                                      outputs[kIndex2]));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(Conv2DGrad, Conv2DGradAclnnKernelMod);
}  // namespace kernel
}  // namespace mindspore
