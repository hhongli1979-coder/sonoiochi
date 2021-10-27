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

#include "runtime/framework/actor/control_flow/gather_actor.h"
#include "runtime/framework/actor/control_flow/entrance_actor.h"

namespace mindspore {
namespace runtime {
GatherActor::GatherActor(const std::string &name, const AID &memory_manager_aid,
                         const std::vector<KernelWithIndex> &parameters, const AnfNodePtr &node)
    : ControlActor(name, KernelTransformType::kGatherActor, memory_manager_aid, parameters, node) {
  input_parameters_num_ = parameters.size();
}

void GatherActor::FetchInputRealParameter(OpContext<DeviceTensor> *const context) {}

bool GatherActor::CheckRunningCondition(const OpContext<DeviceTensor> *context) const { return false; }

void GatherActor::SendOutput(OpContext<DeviceTensor> *const context) {}

void GatherActor::EraseInput(const OpContext<DeviceTensor> *const context) {}
}  // namespace runtime
}  // namespace mindspore
