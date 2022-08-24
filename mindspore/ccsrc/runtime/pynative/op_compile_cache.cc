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

#include "runtime/pynative/op_compile_cache.h"

namespace mindspore::pynative {
OpCompileCache &OpCompileCache::GetInstance() {
  static OpCompileCache instance;
  return instance;
}

KernelGraphPtr OpCompileCache::GetGraph(const GraphInfo &graph_info) const {
  auto iter = graph_cache_.find(graph_info);
  if (iter == graph_cache_.end()) {
    return nullptr;
  }
  return iter->second;
}

const std::vector<session::KernelWithIndex> &OpCompileCache::GetGraphOutput(uint32_t graph_id) const {
  auto iter = graph_output_nodes_.find(graph_id);
  if (iter == graph_output_nodes_.end()) {
    MS_LOG(EXCEPTION) << "Graph output not exist, graph id " << graph_id;
  }
  return iter->second;
}

void OpCompileCache::SaveGraph(const GraphInfo &graph_info, const KernelGraphPtr &graph) {
  graph_cache_[graph_info] = graph;
}

void OpCompileCache::SaveGraphOutput(uint32_t graph_id, const std::vector<session::KernelWithIndex> &graph_outputs) {
  graph_output_nodes_[graph_id] = graph_outputs;
}

void OpCompileCache::Erase(const GraphInfo &graph_info, uint32_t graph_id) {
  (void)graph_cache_.erase(graph_info);
  (void)graph_output_nodes_.erase(graph_id);
}
}  // namespace mindspore::pynative
