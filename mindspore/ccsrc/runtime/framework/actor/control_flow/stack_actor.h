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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_STACK_ACTOR_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_STACK_ACTOR_H_

#include <vector>
#include <string>
#include <memory>
#include <unordered_map>
#include <stack>
#include "runtime/framework/actor/actor_common.h"
#include "runtime/framework/actor/control_flow/control_actor.h"

namespace mindspore {
namespace runtime {
// Stack actor is used to record those device actors that need additional storage in recursive scenes.
// The execution steps of the stack actor:
// 1. Accept a copy of all direct parameters and push them to the stack
// 2. Notify gather actor can be executed
// 3. Receive the output of exit actor
// 4. send output.
class StackActor : public ControlActor {
 public:
  StackActor(const std::string &name, const AID &memory_manager_aid, const std::vector<KernelWithIndex> &parameters);
  ~StackActor() override = default;

  void CollectRealParameter(std::vector<KernelWithIndex> real_parameters, size_t position,
                            OpContext<DeviceTensor> *const context) override;
  // The memory related operation interface.
  void SendMemoryAllocReq(OpContext<DeviceTensor> *context) override;
  // The callback after memory alloc finished.
  void OnMemoryAllocFinish(OpContext<DeviceTensor> *context) override;

 protected:
  void FetchInputRealParameter(OpContext<DeviceTensor> *const context) override;
  bool CheckRunningCondition(const OpContext<DeviceTensor> *context) const override;
  void EraseInput(const OpContext<DeviceTensor> *const context) override;
  void SendOutput(OpContext<DeviceTensor> *const context) override;

  // Fetch the device address need to be copied.
  void FetchInputParameterDeviceTensor(OpContext<DeviceTensor> *const context);
  // Check whether the device address that needs to be copied is received completely.
  bool CheckCopyCondition(const OpContext<DeviceTensor> *context) const;

 private:
  friend class GraphScheduler;
  void CopyDeviceAddress(OpContext<DeviceTensor> *context);

  // The backend parameter is used to save the backend node corresponding to the device tensor in the stack.
  // When these device tensors are used as output, they need to be placed in the node of the result arrow,
  // so these nodes need to be saved.
  std::vector<KernelWithIndex> backend_parameters_;

  // Input data.
  // Direct parameters refer to the input from parameters and kernels, this part of the input needs to be copied
  // and placed in the stack.
  std::unordered_map<int, std::unordered_map<size_t, std::vector<KernelWithIndex>>> input_direct_parameters_;
  size_t input_direct_parameters_num_;

  // The input data records that the stack actor is copied from the input nodes and needs to be stored in the
  // device tensor in the stack. This part of the device tensor does not belong to any node, and it will be
  // cleaned up directly after the stack is popped.
  std::unordered_map<int, std::unordered_map<size_t, std::stack<DeviceTensor *>>> input_data_;
  // The device tensors for memory alloc and free.
  std::vector<DeviceTensor *> memory_alloc_list_;
  std::vector<DeviceTensorPtr> memory_free_list_;
  // Device address to be copied.
  std::vector<DeviceTensor *> parameter_device_tensors_;

  // Output arrows.
  // Gather control arrows are those gather actors that can be executed after the copy of the device address is
  // completed. In recursive scenarios, the gather actor needs to be executed after the data is copied, otherwise
  // there will be execution order problems.
  std::vector<AID> output_gather_control_arrows_;
};

using StackActorPtr = std::shared_ptr<StackActor>;
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_CONTROLFLOW_STACK_ACTOR_H_
