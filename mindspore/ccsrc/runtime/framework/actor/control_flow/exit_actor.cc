/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "runtime/framework/actor/control_flow/exit_actor.h"
#include "runtime/framework/actor/output_actor.h"

namespace mindspore {
namespace runtime {
void ExitActor::Init() {}

void ExitActor::CollectBranchId(int branch_id, OpContext<DeviceTensor> *const context) {}

void ExitActor::RunOpControl(AID *const input_control, OpContext<DeviceTensor> *const context) {}

void ExitActor::FetchInputRealParameter(OpContext<DeviceTensor> *const context) {}

bool ExitActor::CheckRunningCondition(const OpContext<DeviceTensor> *context) const { return false; }

void ExitActor::EraseInput(const OpContext<DeviceTensor> *const context) {}

void ExitActor::SendOutput(OpContext<DeviceTensor> *const context) {}
}  // namespace runtime
}  // namespace mindspore
