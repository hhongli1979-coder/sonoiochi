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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_KNOWLEDGE_LIB_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_KNOWLEDGE_LIB_H_
#include <vector>
#include <string>
#include <utility>
#include <nlohmann/json.hpp>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"

namespace mindspore {
namespace opt {
struct FFTSNodeInfo {
  std::vector<uint32_t> core_num;
  std::vector<size_t> cut_type;
  std::vector<size_t> cut_value;
  uint32_t ffts_mode;  // 0 for none, 1 for auto, 2 for mannul
  uint32_t scope_id;
  size_t node_id;  // node hash id
  std::string node_name;
  uint32_t window_size;
  std::vector<std::vector<std::pair<std::string, size_t>>> dependencies;
};

class FFTSKnowledgeLib {
 public:
  explicit FFTSKnowledgeLib(std::string graph_name) : graph_name_(graph_name) {}
  FFTSKnowledgeLib(std::string graph_name, size_t graph_id, HashMap<std::string, FFTSNodeInfo> nodes_info_map)
      : graph_name_(graph_name), graph_id_(graph_id), nodes_info_map_(nodes_info_map) {}
  ~FFTSKnowledgeLib() = default;

  // TODO
  bool LoadFromJson(const nlohmann::json &json) { return true; }
  nlohmann::json ToJson() { return nlohmann::json{}; }
  bool SaveToFile(const std::string &filename) { return true; }

  void AddNodesInfo(const std::vector<FFTSNodeInfo> &nodes_info);
  void AddNodeInfo(const std::string &node_name, const FFTSNodeInfo &node_info);
  bool GetNodeInfo(const std::string &node_name, FFTSNodeInfo *node_info);

  std::string graph_name() { return graph_name_; }
  void set_graph_id(size_t graph_id) { graph_id_ = graph_id; }
  size_t graph_id() { return graph_id_; }

 private:
  std::string graph_name_;
  size_t graph_id_;
  HashMap<std::string, FFTSNodeInfo> nodes_info_map_;
};

using FFTSKnowledgeLibPtr = std::shared_ptr<FFTSKnowledgeLib>;
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_KNOWLEDGE_LIB_H_