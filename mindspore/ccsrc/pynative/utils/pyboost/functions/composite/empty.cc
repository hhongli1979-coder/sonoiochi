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

#include "pynative/utils/pyboost/functions/composite/empty.h"
#include <memory>
#include <string>
#include <vector>
#include "pynative/utils/pyboost/pyboost_utils.h"
#include "pynative/utils/runtime/op_runner.h"
#include "pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/runtime/utils/dispatch/dispatch_env.h"
#include "pynative/utils/pyboost/functions/dispatch.h"
#include "mindspore/core/include/utils/stream_guard.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_e.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
ShapeVector GetShape(const ValueTuplePtr &shape) {
  ShapeVector output_shape;
  for (size_t i = 0; i < shape->size(); ++i) {
    int64_t shape_i = std::static_pointer_cast<Int64Imm>((*shape)[i])->value();
    output_shape.push_back(shape_i);
  }
  return output_shape;
}

TypeId GetDataType(const std::optional<Int64ImmPtr> &dtype) {
  // default type: float32
  TypeId data_type = kNumberTypeFloat32;
  if (dtype.has_value()) {
    data_type = static_cast<TypeId>(GetValue<int64_t>(dtype.value()));
    MS_LOG(DEBUG) << "dtype is not None, output tensor's dtype will be set to " << TypeIdToString(data_type);
  }
  return data_type;
}

device::DeviceType GetEmptyDeviceName(const std::optional<Int64ImmPtr> &device) {
  device::DeviceType device_type = OpRunStatus::Get().device_target();
  if (device.has_value()) {
    auto device_name_enum = GetValue<int64_t>(device.value());
    if (device_name_enum == DEVICE_ASCEND || device_name_enum == DEVICE_NPU_LOWER) {
      device_type = device::DeviceType::kAscend;
    } else if (device_name_enum == DEVICE_CPU || device_name_enum == DEVICE_CPU_LOWER) {
      device_type = device::DeviceType::kCPU;
    } else {
      MS_LOG(EXCEPTION) << "Only support ['CPU', 'Ascend', 'cpu', 'npu'] for device";
    }
  }
  MS_LOG(DEBUG) << "Using '" << device::GetDeviceNameByType(device_type) << "' as the device";
  return device_type;
}
}  // namespace

tensor::TensorPtr empty(const ValueTuplePtr &size, const std::optional<Int64ImmPtr> &dtype,
                        const std::optional<Int64ImmPtr> &device, const BoolImmPtr &pin_memory) {
  MS_LOG(DEBUG) << "In empty function";

  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(size, dtype, device, pin_memory);
  } else {
    device_target = OpRunStatus::Get().device_target();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  bool skip_tracker = ProfileTracker::ProfileTrackerTask(prim::kPrimEmpty);

  MS_LOG(DEBUG) << "Call EmptyCustomize start";

  ShapeVector output_shape = GetShape(size);
  TypeId data_type = GetDataType(dtype);
  auto device_type = GetEmptyDeviceName(device);

  auto device_ctx = runtime::OpRunner::GetDeviceContext(device_type);
  MS_EXCEPTION_IF_NULL(device_ctx);

  std::vector<tensor::TensorPtr> outputs;
  PyBoostUtils::CreateOutputTensor(data_type, output_shape, &outputs);
  PyBoostUtils::PrepareOpOutputs(device_ctx, CurrentStream::id(), outputs);
  if (pin_memory->value()) {
    if (device_type != device::DeviceType::kCPU) {
      MS_LOG(EXCEPTION) << "Only CPU tensor can be pinned. device should be CPU.";
    }
    auto ascend_device_ctx = runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend);
    if (ascend_device_ctx == nullptr || ascend_device_ctx->device_res_manager_ == nullptr) {
      MS_LOG(EXCEPTION) << "Cannot find Ascend device context. ascend_device_ctx or device_res_manager is null.";
    }
    auto pin_memory_allocator = ascend_device_ctx->device_res_manager_->pin_mem_allocator();
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto &tensor = outputs[i];
      auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());
      device_address->set_allocator(pin_memory_allocator);
    }
  }

  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([outputs, device_ctx]() {
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_ctx, outputs);
    MS_LOG(DEBUG) << "Run device task Empty end";
  }));

  ProfileTracker::ProfileTrackerInput(prim::kPrimEmpty, skip_tracker, size, dtype, device, pin_memory);
  ProfileTracker::ProfileTrackerOutput(prim::kPrimEmpty, skip_tracker, outputs[0]);

  return outputs[0];
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore