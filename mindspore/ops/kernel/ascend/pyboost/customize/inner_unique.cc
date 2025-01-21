/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/inner_unique.h"

#include <vector>

#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::BaseTensorPtr> InnerUniqueAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                              const BaseTensorPtr &input_tensor,
                                                              const BoolImmPtr &sorted,
                                                              const BoolImmPtr &return_inverse) {
  MS_LOG(DEBUG) << "Run device task 'InnerUnique' start";
  const auto &device_context = op->device_context();
  const auto &stream_id = op->stream_id();
  OpRunner::InferOpOutput(op, input_tensor, sorted, return_inverse);

  auto sorted_imm = GetValue<bool>(sorted);
  auto return_inverse_imm = GetValue<bool>(return_inverse);

  PyBoostUtils::PrepareOpInputs(device_context, stream_id, input_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, op->outputs());

  runtime::Pipeline::Get().WaitForward();

  const auto &outputs = op->outputs();
  // Malloc for input tensors
  PyBoostUtils::MallocOpInputs(device_context, input_tensor);
  // Malloc for output tensors
  PyBoostUtils::MallocOpOutputs(device_context, outputs);
  // Run sync
  auto return_value = LAUNCH_ACLNN_SYNC(aclnnUnique, device_context, stream_id, input_tensor, sorted_imm,
                                        return_inverse_imm, outputs[kIndex0], outputs[kIndex1]);
  const auto &cache_func_ptr = std::get<kIndex2>(return_value);
  auto all_acl_tensor = cache_func_ptr(transform::ProcessCacheType::kGetOutputShape, {});

  // update shape
  auto output_real_shape0 = all_acl_tensor[kIndex4];
  auto output_real_shape1 = all_acl_tensor[kIndex5];
  auto simple_infer_ptr = op->output_value_simple_info();
  simple_infer_ptr->shape_vector_ = ShapeArray{output_real_shape0, output_real_shape1};

  op->UpdateOutputShape(op->output(kIndex0), output_real_shape0);
  op->UpdateOutputShape(op->output(kIndex1), output_real_shape1);
  MS_LOG(DEBUG) << "Run device task 'InnerUnique' end";

  const auto &release_func = std::get<kIndex3>(return_value);
  if (release_func) {
    release_func();
  }

  return outputs;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
