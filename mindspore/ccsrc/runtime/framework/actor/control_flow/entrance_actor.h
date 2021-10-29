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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_ENTRANCE_ACTOR_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_ENTRANCE_ACTOR_H_

#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <stack>
#include <queue>
#include "runtime/framework/actor/actor_common.h"
#include "runtime/framework/actor/control_flow/control_actor.h"

namespace mindspore {
namespace runtime {
// Entrance actor is used in the control flow to receive a set of result arrow and a branch id and then send
// the data to the corresponding actor. It is the entry point for subgraph execution.
class EntranceActor : public ControlActor {
 public:
  EntranceActor(const std::string &name, const AID &memory_manager_aid, const std::vector<KernelWithIndex> &parameters,
                const AnfNodePtr &node)
      : ControlActor(name, KernelTransformType::kEntranceActor, memory_manager_aid, parameters, node) {
    device_contexts_.resize(parameters.size());
    input_device_tensors_.resize(parameters.size());
  }
  ~EntranceActor() override = default;
  void RunOpControl(AID *const input_control, OpContext<DeviceTensor> *const context) override;
  // The entrance actor run when receive the real parameter nodes and branch id.
  void CollectRealParametersAndBranchId(const std::vector<KernelWithIndex> &real_parameters, int branch_id,
                                        OpContext<DeviceTensor> *const context);

 protected:
  void FetchInputRealParameter(OpContext<DeviceTensor> *const context) override;
  bool CheckRunningCondition(const OpContext<DeviceTensor> *context) const override;
  void EraseInput(const OpContext<DeviceTensor> *const context) override;
  void SendOutput(OpContext<DeviceTensor> *const context) override;

 private:
  friend class GraphScheduler;
  // Is actor ready indicates whether the entrance actor can be executed. In the control flow, the subgraph is an
  // atomic operation, and execution can only continue after the output of the corresponding exit actor is completed.
  // At this time, the exit actor will notify the entrance actor to change the ready to true.
  bool is_actor_ready_{true};

  // Input data.
  std::unordered_map<int, std::queue<std::vector<KernelWithIndex>>> input_batch_op_results_;
  std::unordered_map<int, std::queue<int>> input_branch_ids_;
  std::vector<KernelWithIndex> input_nodes_;

  // Output arrows.
  std::vector<AID> output_branch_id_arrows_;
};

using EntranceActorPtr = std::shared_ptr<EntranceActor>;
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_ENTRANCE_ACTOR_H_
