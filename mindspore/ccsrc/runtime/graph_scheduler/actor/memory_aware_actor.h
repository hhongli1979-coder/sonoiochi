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

#ifndef MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEMORY_AWARE_ACTOR_H_
#define MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEMORY_AWARE_ACTOR_H_

#include <utility>
#include <string>
#include <vector>
#include <algorithm>
#include "runtime/graph_scheduler/actor/abstract_actor.h"
#include "runtime/graph_scheduler/device_tensor_store.h"

namespace mindspore {
namespace runtime {
// The actor represents a set of common memory related operations of actor.
class MemoryAwareActor : public AbstractActor {
 public:
  explicit MemoryAwareActor(const std::string &name, KernelTransformType type, const AID *recorder_aid,
                            const AID &memory_manager_aid)
      : AbstractActor(name, type, recorder_aid), memory_manager_aid_(memory_manager_aid) {}
  ~MemoryAwareActor() override = default;

  virtual void SendMemoryAllocReq(OpContext<DeviceTensor> *const context) {}
  virtual void SendMemoryFreeReq(OpContext<DeviceTensor> *const context) {}
  virtual void OnMemoryAllocFinish(OpContext<DeviceTensor> *const context) {}

 protected:
  friend class GraphScheduler;

  // The processing after actor run: 1.erase input, 2.free memory, 3.send output.
  void PostRun(OpContext<DeviceTensor> *const context) {
    // The input is invalid and needs to be erased when finish run.
    EraseInput(context);

    // Note that SendMemoryFreeReq must be in front of SendOutput, because SendOutput will trigger SendMemoryAllocReq of
    // the next actor and the actor is asynchronous execution. So it is necessary to ensure that SendMemoryFreeReq of
    // the current actor is in front of SendMemoryAllocReq of the next actor.  One is to reuse the memory more fully,
    // the other is to ensure the execution order and avoid the illegal memory timing problem.
    SendMemoryFreeReq(context);

    SendOutput(context);
  }

  void UpdateOutputInfo(const CNodePtr &cnode) {
    auto kernel_mod = AnfAlgo::GetKernelMod(cnode);
    MS_EXCEPTION_IF_NULL(kernel_mod);
    if (!kernel_mod->IsNeedWait()) {
      return;
    }

    // Update output shape and type
    kernel_mod->Wait();
    auto output_tensor = kernel_mod->GetOutputs();
    if (!output_tensor.empty()) {
      std::vector<TypeId> type_ids;
      std::vector<std::vector<size_t>> shapes;
      size_t output_num = output_tensor.size();
      for (size_t i = 0; i < output_num; ++i) {
        MS_EXCEPTION_IF_NULL(output_tensor[i]);
        auto out_shape = output_tensor[i]->GetShapeVector();
        std::vector<size_t> u_out_shape;
        std::transform(out_shape.begin(), out_shape.end(), std::back_inserter(u_out_shape), LongToSize);
        shapes.emplace_back(std::move(u_out_shape));
        type_ids.emplace_back(output_tensor[i]->GetDtype());
      }
      common::AnfAlgo::SetOutputInferTypeAndShape(type_ids, shapes, cnode.get());
    }

    // Update output addrs size
    auto kernel_info = dynamic_cast<KernelInfo *>(cnode->kernel_info());
    MS_EXCEPTION_IF_NULL(kernel_info);
    UpdateOutputAddrSize(kernel_info, cnode);

    // Update the shape of internal parameter.
    for (auto &internal_parameter_iter : internal_parameters_) {
      auto internal_parameter = internal_parameter_iter.second.lock();
      MS_EXCEPTION_IF_NULL(internal_parameter);
      common::AnfAlgo::SetOutputInferTypeAndShape(
        {common::AnfAlgo::GetOutputInferDataType(cnode, internal_parameter_iter.first)},
        {common::AnfAlgo::GetOutputInferShape(cnode, internal_parameter_iter.first)}, internal_parameter.get());
    }
  }

  // The id of memory manager actor. Send message to it for alloc and free memory.
  const AID memory_manager_aid_;
};
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_FRAMEWORK_ACTOR_MEMORY_AWARE_ACTOR_H_
