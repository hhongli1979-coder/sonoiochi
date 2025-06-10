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

#include "runtime/graph_scheduler/actor/memory_aware_actor.h"
#include "utils/vlog_value.h"

namespace mindspore {
namespace runtime {
// The processing after actor run: 1.erase input, 2.free memory, 3.send output.
void MemoryAwareActor::PostRun(OpContext<KernelTensor> *const context) {
  // The input is invalid and needs to be erased when finish run.
  EraseInput(context);
  MS_VLOG(VL_RUNTIME_FRAMEWORK_ACTOR) << "Output data size:" << output_data_.size() << " for actor:" << GetAID();
  IncreaseNewRefCounts(context);
  // Note that SendMemoryFreeReq must be in front of SendOutput, because SendOutput will trigger SendMemoryAllocReq of
  // the next actor and the actor is asynchronous execution. So it is necessary to ensure that SendMemoryFreeReq of
  // the current actor is in front of SendMemoryAllocReq of the next actor.  One is to reuse the memory more fully,
  // the other is to ensure the execution order and avoid the illegal memory timing problem.
  SendMemoryFreeReq(context);

  SendOutput(context);
}
}  // namespace runtime
}  // namespace mindspore
