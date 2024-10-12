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
#include "kernel/ascend/opapi/aclnn/view/slice_ext_view.h"

#include <algorithm>
#include <vector>
#include <map>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "kernel/ascend/opapi/aclnn/view/view_utils.h"
#include "mindspore/ops/view/slice_ext_strides_calc.h"
#include "mindspore/ops/view/view_strides_calculator.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace kernel {

void SliceExtView::UpdateOutputTensorInfo(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  if (disable_view_) {
    dim_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex1]);
    start_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex2]);
    end_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex3]);
    step_ = transform::ConvertKernelTensor<int64_t>(inputs[kIndex4]);
    shape_ = inputs[0]->GetShapeVector();
    int shape_size = SizeToLong(shape_.size());
    dim_ = dim_ < 0 ? dim_ + shape_size : dim_;
    auto dim_value = shape_[dim_];
    start_ = start_ < 0 ? start_ + dim_value : start_;
    end_ = end_ < 0 ? end_ + dim_value : end_;
    if (start_ < 0) {
      start_ = 0;
    } else if (start_ > dim_value) {
      start_ = dim_value;
    }

    if (end_ < start_) {
      end_ = start_;
    } else if (end_ > dim_value) {
      end_ = dim_value;
    }
    GetWorkspaceForResize(inputs[kIndex0], dim_, start_, end_, step_, outputs[kIndex0]);
    return;
  }
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(inputs[kIndex0]);
  const auto dim = inputs[kIndex1]->GetValueWithCheck<int64_t>();
  const auto start = inputs[kIndex2]->GetValueWithCheck<int64_t>();
  const auto end = inputs[kIndex3]->GetValueWithCheck<int64_t>();
  const auto step = inputs[kIndex4]->GetValueWithCheck<int64_t>();
  info_ = ops::SliceExtStridesCalc(old_info, dim, start, end, step);
  info_[0]->ori_size = inputs[0]->size();
  outputs[kIndex0]->set_tensor_storage_info(info_[0]);
  GEN_EXECUTOR_FOR_VIEW(op_type_, inputs, outputs);
}

void SliceExtView::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  UpdateOutputTensorInfo(inputs, outputs);
}

bool SliceExtView::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                          const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  if (disable_view_) {
    MS_EXCEPTION_IF_NULL(stream_ptr);
    if (start_ == end_) {
      auto output_shape = shape_;
      output_shape[dim_] = 0;
      outputs[kIndex0]->SetShapeVector(output_shape);
    } else {
      RunOp(stream_ptr, workspace, inputs[kIndex0], dim_, start_, end_, step_, outputs[kIndex0]);
    }
  }
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(SliceExt, SliceExtView);
}  // namespace kernel
}  // namespace mindspore
