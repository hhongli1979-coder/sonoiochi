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

#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include <vector>
#include <string>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"

namespace mindspore {
namespace opt {
void FFTSKnowledgeLib::AddNodesInfo(const std::vector<FFTSNodeInfo> &nodes_info) {
  for (const auto &node_info : nodes_info) {
    AddNodeInfo(node_info.node_name, node_info);
  }
}

void FFTSKnowledgeLib::AddNodeInfo(const std::string &node_name, const FFTSNodeInfo &node_info) {
  nodes_info_map_[node_name] = node_info;
}

bool FFTSKnowledgeLib::GetNodeInfo(const std::string &node_name, FFTSNodeInfo *node_info) {
  if (nodes_info_map_.find(node_name) == nodes_info_map_.end()) {
    return false;
  }
  *node_info = nodes_info_map_[node_name];
  return true;
}
}  // namespace opt
}  // namespace mindspore