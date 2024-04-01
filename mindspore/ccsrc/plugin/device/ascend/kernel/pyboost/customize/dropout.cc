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

#include "plugin/device/ascend/kernel/pyboost/customize/dropout.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "runtime/device/device_address_utils.h"
#include "transform/graph_ir/op_adapter_base.h"
#include "ops/ops_func_impl/dropout.h"
// #include "ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr DropoutAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &x,
                                             const std::optional<FP32ImmPtr> &keep_prob,
                                             const std::optional<Int64ImmPtr> &Seed0,
                                             const std::optional<Int64ImmPtr> &Seed1) {
  MS_LOG(ERROR) << "start DropoutAscendCustomize==================================";
  // auto kPrimDropoutAsend = std::make_shared<Primitive>("DropoutAsend");
  // auto op_def = mindspore::ops::GetOpDef(op->primitive()->name());
  // op_def.func_impl_ = ops::DropoutAscendFuncImpl
  // op->set_primitive(prim::kPrimDropoutAscend);
  // MS_LOG(ERROR) << op->primitive()->name();
  // OpRunner::InferOpOutput(op, x, keep_prob, Seed0, Seed1);
  // infer output:
  std::vector<AbstractBasePtr> input_abs{};
  input_abs.emplace_back(AbstractConvertFunc::ConvertAbstract(x));
  input_abs.emplace_back(AbstractConvertFunc::ConvertAbstract(keep_prob));
  input_abs.emplace_back(AbstractConvertFunc::ConvertAbstract(Seed0));
  input_abs.emplace_back(AbstractConvertFunc::ConvertAbstract(Seed1));
  op->set_input_abs(input_abs);

  ops::DropoutAscendFuncImpl dropout_ascend_func_impl;
  auto shape = dropout_ascend_func_impl.InferShape(op->primitive(), input_abs);
  auto type = dropout_ascend_func_impl.InferType(op->primitive(), input_abs);
  auto output_abs = mindspore::abstract::MakeAbstract(shape, type);
  MS_EXCEPTION_IF_NULL(output_abs);
  MS_LOG(ERROR) << "DropoutAscend infer by abstract, get output " << output_abs->ToString();
  op->set_output_abs(output_abs);
  std::vector<tensor::BaseTensorPtr> outputs;
  PyBoostUtils::CreateOutputTensor(output_abs, &outputs);
  op->set_outputs(outputs);
  AbstractConvertFunc::CacheAbstract(output_abs);

  // Create device address for input/output tensors.
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), x);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, x, keep_prob, Seed0, Seed1]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(op->device_context(), x);
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(op->device_context(), outputs);
    auto keep_prob_value = static_cast<double>(keep_prob.value()->value());
    auto p = 1 - keep_prob_value;
    auto seed0_value = static_cast<int64_t>(Seed0.value()->value());
    auto seed1_value = static_cast<int64_t>(Seed1.value()->value());
    std::vector<int64_t> x_shape = x->shape();
    MS_LOG(ERROR) << "aclnnDropoutGenMask==================================";
    LAUNCH_ACLNN(aclnnDropoutGenMask, device_context, op->stream_id(), x_shape, p, seed0_value, seed1_value,
                 outputs[1]);
    MS_LOG(ERROR) << "aclnnDropoutDoMask==================================";
    LAUNCH_ACLNN(aclnnDropoutDoMask, device_context, op->stream_id(), x, outputs[1], p, outputs[0]);
  }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
