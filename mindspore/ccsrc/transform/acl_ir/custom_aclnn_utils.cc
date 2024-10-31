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
#include "transform/acl_ir/custom_aclnn_utils.h"
#include "runtime/pynative/op_runner.h"
#include "mindspore/ops/kernel/common/pyboost/pyboost_utils.h"
#include "runtime/device/device_address_utils.h"
namespace mindspore::custom {

MemBlock::MemBlock(size_t size) {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  ptr_ = device_context->device_res_manager_->AllocateMemory(size, stream_id);
  if (ptr_ == nullptr) {
    MS_LOG(EXCEPTION) << "Alloc failed, size:" << size << ", stream_id:" << stream_id;
  }
}

MemBlock::~MemBlock() {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  device_context->device_res_manager_->FreeMemory(ptr_);
}

void *CustomUtils::GetCurrentStream() {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  return device_context->device_res_manager_->GetStream(stream_id);
}

void *CustomUtils::AllocateMemory(size_t size) {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  return device_context->device_res_manager_->AllocateMemory(size, stream_id);
}
void CustomUtils::FreeMemory(void *ptr) {
  auto device_context = runtime::OpRunner::GetDeviceContext("Ascend");
  return device_context->device_res_manager_->FreeMemory(ptr);
}

}  // namespace mindspore::custom