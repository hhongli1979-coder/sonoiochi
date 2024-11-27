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

#include "kernel/ascend/opapi/aclnn/pixel_shuffle_aclnn_kernel.h"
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

void PixelShuffleAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  input_shape_ = inputs[kIndex0]->GetShapeVector();
  shape_dims_ = SizeToLong(intput_shape_.size());
  upscale_factor_ = inputs[kIndex1]->GetOptionalValueWithCheck<int64_t>();
  GetWorkspaceForResize(inputs[kIndex0], upscale_factor_, outputs[kIndex0]);
}

bool PixelShuffleAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                                const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  int64_t c = intput_shape_[shape_dims_ - 3];
  int64_t h = intput_shape_[shape_dims_ - 2];
  int64_t w = intput_shape_[shape_dims_ - 1];
  const auto NUM_NON_BATCH_DIMS = 3;
  const auto self_sizes_batch_end = intput_shape_.end() - NUM_NON_BATCH_DIMS;
  int64_t upscale_factor_squared = upscale_factor_ * upscale_factor_;
  int64_t oc = c / upscale_factor_squared;
  int64_t oh = h * upscale_factor_;
  int64_t ow = w * upscale_factor_;
  std::vector<int64_t> added_dims_shape(intput_shape_.begin(), self_sizes_batch_end);
  added_dims_shape.insert(added_dims_shape.end(), {oc, upscale_factor_, upscale_factor_, h, w});

  // auto reshape_input_shape = CreateTargetReshape(added_dims_shape);
  // auto reshape_op = CREATE_PYBOOST_OP(Reshape, op->device_context()->device_context_key_.device_name_);
  // const auto input_reshaped = reshape_op->Call(input_tensor, reshape_input_shape);

  std::vector<int64_t> permutation(intput_shape_.begin(), self_sizes_batch_end);
  std::iota(permutation.begin(), permutation.end(), 0);
  permutation.insert(permutation.end(),
                     {shape_dims_ - 3 /* oc */, shape_dims_ /* h */, shape_dims_ - 2 /* 1upscale_factor */,
                      shape_dims_ + 1 /* w */, shape_dims_ - 1 /* 2nd upscale_factor_ */});
  // auto permute_input_shape = CreateTargetReshape(permutation);
  // auto transpose_op = CREATE_PYBOOST_OP(Transpose, op->device_context()->device_context_key_.device_name_);
  // const auto input_permuted = transpose_op->Call(input_reshaped, permute_input_shape);

  std::vector<int64_t> final_shape(intput_shape_.begin(), self_sizes_batch_end);
  final_shape.insert(final_shape.end(), {oc, oh, ow});
  // auto final_input_shape = CreateTargetReshape(final_shape);
  // reshape_op->Call(input_permuted, final_input_shape);
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(PixelShuffle, PixelShuffleAscend);
}  // namespace kernel
}  // namespace mindspore
