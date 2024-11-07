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

#include "kernel/ascend/pyboost/customize/pixel_shuffle.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "kernel/common/pyboost/auto_generate/reshape.h"
#include "kernel/ascend/pyboost/auto_generate/transpose.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

std::shared_ptr<ValueTuple> CreateTargetReshape(std::vector<int64_t> &src_shape) {
  std::vector<ValuePtr> expect_input_shape;
  for (auto it = src_shape.begin(); it != src_shape.end(); ++it) {
    expect_input_shape.emplace_back(std::make_shared<Int64Imm>(*it));
  }
  return std::make_shared<ValueTuple>(expect_input_shape);
}

tensor::BaseTensorPtr PixelShuffleAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                  const BaseTensorPtr &input_tensor,
                                                  const Int64ImmPtr &upscale_factor_ptr) {
  MS_LOG(DEBUG) << "Call PixelShuffle start";
  OpRunner::InferOpOutput(op, input_tensor, upscale_factor_ptr);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  auto intput_shape = input_tensor->shape();
  auto shape_dims = SizeToLong(intput_shape.size());
  const auto upscale_factor = GetValue<int64_t>(upscale_factor_ptr);
  int64_t c = intput_shape[shape_dims - 3];
  int64_t h = intput_shape[shape_dims - 2];
  int64_t w = intput_shape[shape_dims - 1];
  const auto NUM_NON_BATCH_DIMS = 3;
  const auto self_sizes_batch_end = intput_shape.end() - NUM_NON_BATCH_DIMS;
  int64_t upscale_factor_squared = upscale_factor * upscale_factor;
  int64_t oc = c / upscale_factor_squared;
  int64_t oh = h * upscale_factor;
  int64_t ow = w * upscale_factor;
  std::vector<int64_t> added_dims_shape(intput_shape.begin(), self_sizes_batch_end);
  added_dims_shape.insert(added_dims_shape.end(), {oc, upscale_factor, upscale_factor, h, w});

  auto reshape_input_shape = CreateTargetReshape(added_dims_shape);
  auto reshape_op = CREATE_PYBOOST_OP(Reshape, op->device_context()->device_context_key_.device_name_);
  const auto input_reshaped = reshape_op->Call(input_tensor, reshape_input_shape);

  std::vector<int64_t> permutation(intput_shape.begin(), self_sizes_batch_end);
  std::iota(permutation.begin(), permutation.end(), 0);
  permutation.insert(permutation.end(),
                     {shape_dims - 3 /* oc */, shape_dims /* h */, shape_dims - 2 /* 1upscale_factor */,
                      shape_dims + 1 /* w */, shape_dims - 1 /* 2nd upscale_factor */});
  auto permute_input_shape = CreateTargetReshape(permutation);
  auto transpose_op = CREATE_PYBOOST_OP(Transpose, op->device_context()->device_context_key_.device_name_);
  const auto input_permuted = transpose_op->Call(input_reshaped, permute_input_shape);

  std::vector<int64_t> final_shape(intput_shape.begin(), self_sizes_batch_end);
  final_shape.insert(final_shape.end(), {oc, oh, ow});
  auto final_input_shape = CreateTargetReshape(final_shape);
  reshape_op->Call(input_permuted, final_input_shape);
  op->set_outputs(reshape_op->outputs());
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
