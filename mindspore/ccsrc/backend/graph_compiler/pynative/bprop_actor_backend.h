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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_ACTOR_BACKEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_ACTOR_BACKEND_H_

#include <string>
#include "backend/graph_compiler/backend_base.h"
#include "runtime/pynative/graph_adapter.h"

namespace mindspore {
namespace compile {
class BACKEND_EXPORT BpropActorBackend : public MindRTBackendBase {
 public:
  BpropActorBackend(const std::string &backend_name, const std::string &device_name, uint32_t device_id)
      : MindRTBackendBase(backend_name, device_name, device_id) {}
  const ActorInfo &CompileGraphs(const FuncGraphPtr &func_graph) override;

  void RunGraph(const ActorInfo &actor_info, const VectorRef &args, VectorRef *outputs) override;

 private:
  pynative::GraphAdapter graph_adapter_;
};
}  // namespace compile
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_ACTOR_BACKEND_H_
