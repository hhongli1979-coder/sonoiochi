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

#include "runtime/framework/actor/control_flow/switch_actor.h"
#include "runtime/framework/actor/control_flow/entrance_actor.h"
#include "abstract/utils.h"
#include "runtime/framework/actor/output_actor.h"

namespace mindspore {
namespace runtime {
SwitchActor::SwitchActor(const std::string &name, const AID &memory_manager_aid,
                         const std::vector<KernelWithIndex> &parameters, const AnfNodePtr &node)
    : ControlActor(name, KernelTransformType::kSwitchActor, memory_manager_aid, parameters, node) {
  input_parameters_num_ = formal_parameters_.size();
  device_contexts_.resize(input_parameters_num_);
}

void SwitchActor::Init() {}

void SwitchActor::FetchInputRealParameter(OpContext<DeviceTensor> *const context) {}

bool SwitchActor::CheckRunningCondition(const OpContext<DeviceTensor> *context) const { return false; }

void SwitchActor::EraseInput(const OpContext<DeviceTensor> *const context) {}

void SwitchActor::SendOutput(OpContext<DeviceTensor> *const context) {}

size_t SwitchActor::GetIndex(const OpContext<DeviceTensor> *const context) const { return 0; }
}  // namespace runtime
}  // namespace mindspore
