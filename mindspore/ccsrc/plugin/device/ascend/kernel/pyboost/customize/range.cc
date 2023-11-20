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

#include "plugin/device/ascend/kernel/pyboost/customize/range.h"
#include <memory>
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
tensor::TensorPtr RangeAscendCall(const device::DeviceContext *device_context, const ScalarPtr &start,
                                 const ScalarPtr &end, const ScalarPtr &step,
                                 const TypePtr &out_dtype, const std::vector<tensor::TensorPtr> &outputs) {
  MS_LOG(DEBUG) << "Call start";
  if (outputs.empty()) {
    MS_LOG(EXCEPTION) << "outputs is empty";
    return nullptr;
  }
  auto stream_ptr = device_context->device_res_manager_->GetStream(kDefaultStreamIndex);
  LAUNCH_ACLNN(aclnnRange, device_context, stream_ptr, start, end, step, out_dtype, outputs[0]);
  MS_LOG(DEBUG) << "Launch end";
  return outputs[0];
}
}  // namespace

TypePtr InferType(ScalarPtr &start, ScalarPtr &end, ScalarPtr &step) {
  auto start_type_id = start->type()->type_id();
  auto end_type_id = start->type()->type_id();
  auto step_type_id = start->type()->type_id();

  if (start_type_id == kNumberTypeFloat32 || end_type_id == kNumberTypeFloat32 || step_type_id == kNumberTypeFloat32) {
    return kFloat32;
  }
  return start_type->Clone(), ;
}



tensor::TensorPtr RangeAscendCustomize(const std::shared_ptr<OpRunner> &op, const ScalarPtr &start,
                                       const ScalarPtr &end, const ScalarPtr &step,
                                       const std::optional<TypePtr> &dtype) {
  OpRunner::InferOpOutput(op, start, end, step, dtype);
  // Convert ValuePtr to c++ scalar

  TypePtr out_dtype;
  if (!dtype.has_value()) {
    out_dtype = InferType(start, end, step);
  } else {
    out_dtype = dtype.value();
  }

//   if (start->isa<Int64Imm>()) {
//     auto start = GetValue<int64_t>(start);
//   } else {
//     auto start = GetValue<float>(start);
//   }

//   auto start = GetValue<float>(start);
//   auto end = GetValue<float>(end);
//   auto step = GetValue<float>(step);


  // Async
  DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>(
    [op, start, end, step, out_dtype]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for output tensors
      PrepareOpOutputs(device_context, outputs, op->device_sync_promises());
      RangeAscendCall(device_context, start, end, step, out_dtype, outputs);
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore