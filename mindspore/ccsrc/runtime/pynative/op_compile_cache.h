/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_OP_COMPILE_CACHE_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_OP_COMPILE_CACHE_H_

#include <vector>
#include "backend/common/session/kernel_graph.h"
#include "backend/common/session/session_basic.h"

namespace mindspore::pynative {
// Share op graph compile caches between multiple Graphs.
class OpCompileCache {
 public:
  static OpCompileCache &GetInstance();

  KernelGraphPtr GetGraph(const GraphInfo &graph_info) const;
  void SaveGraph(const GraphInfo &graph_info, const KernelGraphPtr &graph);
  const std::vector<session::KernelWithIndex> &GetGraphOutput(uint32_t graph_id) const;
  void SaveGraphOutput(uint32_t graph_id, const std::vector<session::KernelWithIndex> &graph_outputs);
  void Erase(const GraphInfo &graph_info, uint32_t graph_id);

 private:
  OpCompileCache() = default;
  ~OpCompileCache() = default;
  DISABLE_COPY_AND_ASSIGN(OpCompileCache);

  mindspore::HashMap<GraphInfo, KernelGraphPtr> graph_cache_;
  mindspore::HashMap<GraphId, std::vector<session::KernelWithIndex>> graph_output_nodes_;
};
}  // namespace mindspore::pynative
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_OP_COMPILE_CACHE_H_
