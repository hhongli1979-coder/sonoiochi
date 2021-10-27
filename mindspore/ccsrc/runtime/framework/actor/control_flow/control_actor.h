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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_CONTROL_ACTOR_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_CONTROL_ACTOR_H_

#include <vector>
#include <string>
#include <memory>
#include <map>
#include <unordered_map>
#include <stack>
#include "runtime/framework/actor/actor_common.h"
#include "runtime/framework/actor/abstract_actor.h"
#include "runtime/framework/actor/memory_aware_actor.h"

namespace mindspore {
namespace runtime {
// The control actor is the base class of control flow actor.
class ControlActor : public MemoryAwareActor {
 public:
  ControlActor(const std::string &name, KernelTransformType type, const AID &memory_manager_aid,
               const std::vector<KernelWithIndex> &parameters, const AnfNodePtr &node)
      : MemoryAwareActor(name, type, nullptr, memory_manager_aid), formal_parameters_(parameters), node_(node) {}
  ~ControlActor() override = default;

  void Init();

  size_t FetchNodePosition(const KernelWithIndex &node) const;

  // Receive all real parameters, the kernel actor and the control actor communicate through this interface.
  virtual void CollectRealParameter(std::vector<KernelWithIndex> real_parameters, size_t position,
                                    OpContext<DeviceTensor> *const context);

  // Fetch the real parameters for launch.
  virtual void FetchInputRealParameter(OpContext<DeviceTensor> *const context) {}

  std::vector<DataArrowPtr> output_real_parameter_arrows() const { return output_real_parameter_arrows_; }
  // Formal parameters for control actor.
  std::vector<KernelWithIndex> formal_parameters_;
  // The branch id is the unique identifier of the control actor. In the control flow, there are multiple control
  // actors calling the same subgraph at the same time. At this time, the output of the subgraph needs to be returned
  // to the calling place according to the branch id.
  int branch_id_;

  // Input data.
  // All inputs of actor.
  std::unordered_map<int, std::map<size_t, std::vector<KernelWithIndex>>> input_real_parameters_;
  // Inputs of single step.
  std::map<size_t, std::vector<KernelWithIndex>> input_nodes_;
  // Input num per step.
  size_t input_parameters_num_;
  // The device tensors for output data.
  std::vector<DeviceTensor *> input_device_tensors_;

  // Output arrows.
  // std::vector<DataArrowPtr> output_real_parameter_arrows_;

  // Output data.
  // Cache output data by output index to modify the output data effectively.
  std::vector<std::vector<OpData<DeviceTensor> *>> output_data_by_output_index_;

  // local node for control actor, such as return node for exit actor, switch node for switch actor.
  AnfNodePtr node_;
};

using ControlActorPtr = std::shared_ptr<ControlActor>;
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_CONTROL_ACTOR_H_
