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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_SWITCH_ACTOR_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_SWITCH_ACTOR_H_

#include <vector>
#include <string>
#include <unordered_map>
#include <memory>
#include <utility>
#include "runtime/framework/actor/actor_common.h"
#include "runtime/framework/actor/control_flow/control_actor.h"

namespace mindspore {
namespace runtime {
using mindspore::device::DeviceContext;
using mindspore::session::KernelWithIndex;

constexpr size_t kSwitchCondPos = 1;
constexpr size_t kMaxSwitchCondSize = 8;

// Switch actor is used to execute the branch according to the input condition.
// Switch and SwitchLayer node will be converted to switch actor.
class SwitchActor : public ControlActor {
 public:
  SwitchActor(const std::string &name, const AID &memory_manager_aid, const std::vector<KernelWithIndex> &parameters,
              const AnfNodePtr &node);
  ~SwitchActor() override = default;

  void Init() override;
  const std::unordered_map<int, std::vector<DataArrowPtr>> &output_branch_real_parameter_arrows() const {
    return output_branch_real_parameter_arrows_;
  }

 protected:
  void FetchInputRealParameter(OpContext<DeviceTensor> *const context) override;
  bool CheckRunningCondition(const OpContext<DeviceTensor> *context) const override;
  void EraseInput(const OpContext<DeviceTensor> *const context) override;
  void SendOutput(OpContext<DeviceTensor> *const context) override;

 private:
  friend class GraphScheduler;
  // Get the output branch index of the switch actor.
  size_t GetIndex(const OpContext<DeviceTensor> *const context) const;

  // The store node records the value node input of the switch actor.
  std::vector<std::pair<size_t, std::vector<KernelWithIndex>>> store_nodes_;
  size_t index_;

  // Output arrow, different branches of the switch have different output arrows.
  std::unordered_map<int, std::vector<DataArrowPtr>> output_branch_data_arrows_;
  std::unordered_map<int, std::vector<DataArrowPtr>> output_branch_result_arrows_;
  std::unordered_map<int, std::vector<DataArrowPtr>> output_branch_real_parameter_arrows_;

  //  The output_branch_data_ corresponds to the output_data_arrows_ one by one.
  std::vector<std::vector<std::pair<size_t, OpDataUniquePtr<DeviceTensor>>>> output_branch_data_;
};

using SwitchActorPtr = std::shared_ptr<SwitchActor>;
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_SWITCH_ACTOR_H_
