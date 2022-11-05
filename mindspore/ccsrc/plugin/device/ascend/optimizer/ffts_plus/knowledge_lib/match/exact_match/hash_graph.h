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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_HASH_GRAPH_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_HASH_GRAPH_H_
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <nlohmann/json.hpp>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/match/exact_match/hash_node.h"

namespace mindspore {
namespace opt {
class HashGraph {
 public:
  explicit HashGraph(const KernelGraphPtr &graph);
  ~HashGraph() = default;

  size_t Hash() const;
  void AddHashNode(const CNodePtr &node, const HashNodePtr &hash_node);
  bool GetNodeByHashValue(size_t hash, CNodePtr *node) const;
  bool GetNodeHashValue(const AnfNodePtr &node, size_t *hash) const;

  void DebugHashValue() const;

 private:
  void Init();
  bool CheckHashConflict(size_t hash) const;

  KernelGraphPtr graph_;
  HashMap<CNodePtr, size_t> node_hash_map_;
  HashMap<size_t, CNodePtr> hash_node_map_;
  // list of hash with id
  std::vector<std::string> hash_list_;
  // map {hash without id, id}
  HashMap<size_t, uint32_t> hash_conflict_map_;
};

using HashGraphPtr = std::shared_ptr<HashGraph>;
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_HASH_GRAPH_H_
