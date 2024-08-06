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
#ifndef MINDSPORE_CCSRC_VM_BPROPBACKENDB_H_
#define MINDSPORE_CCSRC_VM_BPROPBACKENDB_H_

#include <list>
#include <memory>
#include <string>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "utils/hash_map.h"
#include "ir/anf.h"
#include "backend/common/session/session_basic.h"
#include "runtime/hardware/device_context.h"
#include "backend/graph_compiler/segment_runner.h"
#include "runtime/graph_scheduler/actor/actor_set.h"
#include "include/common/profiler.h"
#include "include/backend/py_execute_utils.h"
#include "backend/graph_compiler/backend.h"

namespace mindspore {
namespace compile {
class BACKEND_EXPORT BpropBackend : public MindRTBackend {
 public:
  BpropBackend(const std::string &backend_name, const std::string &device_name, uint32_t device_id)
      : MindRTBackend(backend_name, device_name, device_id) {}
  ~BpropBackend() override = default;

  // The parameter root_graph is a root graph, and the root graph maybe contain multiple sub graphs, It will traverse
  // all sub graphs to call CompileGraph.
  const ActorInfo &CompileGraphs(const FuncGraphPtr &func_graph) override;

  // Run Graph in the graph mode.
  void RunGraph(const ActorInfo &actor_info, const VectorRef &args, VectorRef *outputs) override;
};
}  // namespace compile
}  // namespace mindspore
#endif
