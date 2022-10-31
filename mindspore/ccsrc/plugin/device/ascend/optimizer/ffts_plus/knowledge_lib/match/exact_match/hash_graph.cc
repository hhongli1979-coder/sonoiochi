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

#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/match/exact_match/hash_graph.h"
#include <vector>
#include <string>
#include <sstream>
#include <functional>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMaxReHashNum = 20;
}

HashGraph::HashGraph(const KernelGraphPtr &graph) : graph_(graph) { Init(); }

void HashGraph::Init() {
  MS_EXCEPTION_IF_NULL(graph_);
  auto node_list = TopoSort(graph_->return_node());
  for (const auto &node : node_list) {
    if (node->isa<CNode>() && AnfUtils::IsRealKernel(node)) {
      auto cnode = node->cast<CNodePtr>();
      auto hash_node = std::make_shared<HashNode>();
      hash_node->Init(cnode);
      AddHashNode(cnode, hash_node);
    }
  }
}

size_t HashGraph::Hash() const {
  std::ostringstream oss;
  for (const auto &node_hash : hash_list_) {
    oss << node_hash;
  }
  return std::hash<std::string>()(oss.str());
}

bool HashGraph::GetNodeByHashValue(size_t hash, CNodePtr *node) const {
  if (hash_node_map_.find(hash) == hash_node_map_.end()) {
    return false;
  }
  *node = hash_node_map_.at(hash);
  return true;
}

bool HashGraph::GetNodeHashValue(const AnfNodePtr &node, size_t *hash) const {
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (node_hash_map_.find(cnode) == node_hash_map_.end()) {
    return false;
  }
  *hash = node_hash_map_.at(cnode);
  return true;
}

void HashGraph::DebugHashValue() const {
  MS_LOG(INFO) << "Graph hash is " << Hash() << " for graph id " << graph_->graph_id();
  for (const auto &node_hash : node_hash_map_) {
    MS_LOG(INFO) << "Node: " << node_hash.first->fullname_with_scope() << ", hash: " << node_hash.second;
  }
}

bool HashGraph::CheckHashConflict(size_t hash) const {
  auto hash_str = std::to_string(hash);
  return std::any_of(hash_list_.begin(), hash_list_.end(),
                     [hash_str](const std::string &hash) { return hash_str == hash; });
}

void HashGraph::AddHashNode(const CNodePtr &node, const HashNodePtr &hash_node) {
  size_t hash_without_id = hash_node->Hash(false);
  if (hash_conflict_map_.find(hash_without_id) == hash_conflict_map_.end()) {
    hash_conflict_map_[hash_without_id] = 0;
  }

  for (size_t i = 0; i < kMaxReHashNum; ++i) {
    size_t hash = hash_node->Hash();
    if (CheckHashConflict(hash)) {
      hash_node->SetNodeId(++hash_conflict_map_[hash_without_id]);
    } else {
      node_hash_map_.emplace(node, hash);
      hash_node_map_.emplace(hash, node);
      hash_list_.push_back(std::to_string(hash));
      break;
    }
  }
}
}  // namespace opt
}  // namespace mindspore
