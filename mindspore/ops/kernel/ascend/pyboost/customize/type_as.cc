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

#include "kernel/ascend/pyboost/customize/type_as.h"
#include <memory>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void TypeAsAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                           const BaseTensorPtr &other_tensor) {
  MS_LOG(DEBUG) << "TypeAs Launch start";
  auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;
  std::vector<ValuePtr> out_shape;
  const ShapeVector &input_shape = input_tensor->shape();
  std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(out_shape),
                 [](int64_t x) { return MakeValue(x); });
  Int64ImmPtr other_dtype = std::make_shared<Int64Imm>(other_tensor->data_type());
  auto empty_op = CREATE_PYBOOST_OP(Empty, device_name);
  auto empty = empty_op->Call(out_shape, other_dtype, kAscendDevice);
  auto inplace_copy_op = CREATE_PYBOOST_OP(CopyExt, device_name);
  auto output_tensor = inplace_copy_op->Call(empty, input_tensor);
  op->set_outputs({output_tensor});
  MS_LOG(DEBUG) << "TypeAs Launch end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
