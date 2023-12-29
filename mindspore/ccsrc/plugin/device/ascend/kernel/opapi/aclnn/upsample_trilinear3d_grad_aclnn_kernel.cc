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
#include "plugin/device/ascend/kernel/opapi/aclnn/upsample_trilinear3d_grad_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <map>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/stream.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
auto UpsampleTrilinear3DGradGenerate(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs, const std::string op_type) {
  auto input_size = inputs[kIndex1]->GetValueWithCheck<std::vector<int64_t>>();
  std::vector<int64_t> output_size{};
  std::vector<float> scales{0., 0., 0.};
  if (inputs[kIndex2]->GetType()->type_id() != kMetaTypeNone) {
    output_size = inputs[kIndex2]->GetValueWithCheck<std::vector<int64_t>>();
  } else if (inputs[kIndex3]->GetType()->type_id() != kMetaTypeNone) {
    scales = inputs[kIndex3]->GetValueWithCheck<std::vector<float>>();
    for (size_t i = 0; i < scales.size(); ++i) {
      output_size.push_back(static_cast<int64_t>(floor(input_size[i + kDim2] * scales[i])));
    }
  } else {
    MS_LOG(EXCEPTION) << "only one of output_size or scales should be defined";
  }
  bool align_corners = inputs[kIndex4]->GetValueWithCheck<bool>();
  MS_LOG(ERROR) << "input_size : " << input_size;
  MS_LOG(ERROR) << "output_size : " << output_size;
  MS_LOG(ERROR) << "scale_factors: " << scales;
  MS_LOG(ERROR) << "align_corners: " << align_corners;
  MS_LOG(ERROR) << "op_type_: " << op_type;
  double scales_d = scales[0];
  double scales_h = scales[1];
  double scales_w = scales[2];
  auto return_value = GEN_EXECUTOR(op_type, inputs[kIndex0], output_size, input_size, align_corners, scales_d, scales_h,
                                   scales_w, outputs[kIndex0]);
  return return_value;
}

void UpsampleTrilinear3DGradAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                     const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "GetWorkSpaceInfo start";
  UpdateWorkspace(UpsampleTrilinear3DGradGenerate(inputs, outputs, op_type_));
  MS_LOG(ERROR) << "GetWorkSpaceInfo end";
}

bool UpsampleTrilinear3DGradAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &workspace,
                                           const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_LOG(ERROR) << "Launch start";
  MS_EXCEPTION_IF_NULL(stream_ptr);
  ParseGenExecutor(UpsampleTrilinear3DGradGenerate(inputs, outputs, op_type_));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLLNN_KERNEL_FACTORY_REG(UpsampleTrilinear3DGrad, UpsampleTrilinear3DGradAscend);
}  // namespace kernel
}  // namespace mindspore
