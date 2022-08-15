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
#include <memory>
#include <nlohmann/json.hpp>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/match/exact_match/hash_graph.h"

namespace mindspore {
namespace opt {
constexpr auto kFftsKnowledgelib = "ffts_knowledge_lib";
constexpr auto kJsonSuffix = ".json";

struct FFTSNodeInfo {
  std::vector<uint32_t> core_num;
  std::vector<size_t> cut_type;
  std::vector<size_t> cut_value;
  uint32_t ffts_mode;  // 0 for none, 1 for auto, 2 for mannul
  uint32_t scope_id;   // thread scope id
  size_t node_id;      // node hash id
  std::string node_name;
  uint32_t window_size;
  std::vector<std::vector<std::pair<std::string, size_t>>> dependencies;
};

void from_json(const nlohmann::json &json, FFTSNodeInfo &value);

void to_json(nlohmann::json &json, const FFTSNodeInfo &value);

class FFTSKnowledgeLib {
 public:
  FFTSKnowledgeLib() {}
  explicit FFTSKnowledgeLib(const std::string &graph_name) : graph_name_(graph_name) {}
  FFTSKnowledgeLib(const std::string &graph_name, size_t graph_id, const HashMap<size_t, FFTSNodeInfo> &nodes_lib_map)
      : graph_name_(graph_name), graph_id_(graph_id), nodes_lib_map_(nodes_lib_map) {}
  ~FFTSKnowledgeLib() = default;

  nlohmann::json ToJson();
  bool LoadFromJson(const nlohmann::json &json);
  // save the knowledge lib file in json format with file name "graphname_graphid.json" in custom or current path
  void SaveToFile();
  bool LoadFromFile(const std::string &file_path);

  void AddNodesInfo(const std::vector<FFTSNodeInfo> &nodes_info);
  void SetNodeInfo(const std::string &node_name, const FFTSNodeInfo &node_info);
  bool GetNodeInfo(const std::string &node_name, FFTSNodeInfo *node_info);
  void UpdateNodeInfoMap(const HashGraphPtr &hash_graph);

  std::string graph_name() { return graph_name_; }
  void set_graph_id(size_t graph_id) { graph_id_ = graph_id; }
  size_t graph_id() { return graph_id_; }

 private:
  void SaveToFileWithPath(const std::string &dir_path);

  std::string graph_name_;
  size_t graph_id_;
  // {node hash, node_info}, loaded from lib json
  HashMap<size_t, FFTSNodeInfo> nodes_lib_map_;
  // {node_name, node_info}, used with actual graph
  HashMap<std::string, FFTSNodeInfo> nodes_info_map_;
};

using FFTSKnowledgeLibPtr = std::shared_ptr<FFTSKnowledgeLib>;
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_KNOWLEDGE_LIB_H_
