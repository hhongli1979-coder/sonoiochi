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
#include <sys/stat.h>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <limits>
#include "include/common/debug/common.h"
#include "include/common/utils/utils.h"
#include "utils/ms_utils.h"
#include "utils/file_utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kJsonSuffixSize = 5;
}  // namespace

void from_json(const nlohmann::json &json, FFTSNodeInfo &value) {
  json.at("core_num").get_to(value.core_num);
  json.at("cut_type").get_to(value.cut_type);
  json.at("cut_value").get_to(value.cut_value);
  json.at("ffts_mode").get_to(value.ffts_mode);
  json.at("scope_id").get_to(value.scope_id);
  json.at("node_id").get_to(value.node_id);
  json.at("node_name").get_to(value.node_name);
  json.at("window_size").get_to(value.window_size);
  json.at("dependencies").get_to(value.dependencies);
}

void to_json(nlohmann::json &json, const FFTSNodeInfo &value) {
  json = nlohmann::json{
    {"core_num", value.core_num},   {"cut_type", value.cut_type},       {"cut_value", value.cut_value},
    {"ffts_mode", value.ffts_mode}, {"scope_id", value.scope_id},       {"node_id", value.node_id},
    {"node_name", value.node_name}, {"window_size", value.window_size}, {"dependencies", value.dependencies}};
}

FFTSKnowledgeLib::FFTSKnowledgeLib(const std::string &graph_name, size_t graph_id,
                                   const std::vector<FFTSNodeInfo> &nodes_info)
    : graph_name_(graph_name), graph_id_(graph_id) {
  AddNodesInfo(nodes_info);
}

bool FFTSKnowledgeLib::LoadFromJson(const nlohmann::json &json) {
  try {
    json.at("graph_name").get_to(graph_name_);
    json.at("graph_id").get_to(graph_id_);
    std::vector<FFTSNodeInfo> nodes_lib_vec;
    json.at("strategy").at("nodes").get_to(nodes_lib_vec);
    for (const auto &node_lib : nodes_lib_vec) {
      nodes_lib_map_.emplace(node_lib.node_id, node_lib);
    }
  } catch (...) {
    MS_LOG(WARNING) << "Load from json failed, please check json content: " << json.dump();
    return false;
  }
  return true;
}

nlohmann::json FFTSKnowledgeLib::ToJson() const {
  auto json = nlohmann::json{{"graph_name", graph_name_}, {"graph_id", graph_id_}};
  std::vector<FFTSNodeInfo> nodes_lib_vec;
  for (const auto &node_lib : nodes_lib_map_) {
    // cppcheck-suppress useStlAlgorithm
    nodes_lib_vec.push_back(node_lib.second);
  }
  json["strategy"]["nodes"] = nodes_lib_vec;
  return json;
}

void FFTSKnowledgeLib::SaveToFileWithPath(const std::string &dir_path) const {
  std::string file_name = graph_name_ + "_" + std::to_string(graph_id_) + kJsonSuffix;
  std::string file_path = dir_path + "/" + file_name;

  ChangeFileMode(file_path, S_IWUSR);
  std::ofstream fout(file_path);
  if (!fout.is_open()) {
    MS_LOG(WARNING) << "Open file '" << file_path << "' failed!" << ErrnoToString(errno);
    return;
  }
  fout << ToJson();
  fout.close();
  MS_LOG(INFO) << "Save graph tiling lib file `" << file_path << "`.";
  ChangeFileMode(file_path, S_IRUSR);
}

void FFTSKnowledgeLib::SaveToFile() const {
  auto dir_path = GetLibDirPath();
  SaveToFileWithPath(dir_path);
}

bool FFTSKnowledgeLib::LoadFromFile(const std::string &file_path) {
  char real_path_mem[PATH_MAX] = {0};
  if (realpath(common::SafeCStr(file_path), real_path_mem) == nullptr) {
    MS_LOG(INFO) << "Can not get graph tiling lib file path `" << file_path << "`.";
    return false;
  }
  std::string real_path(real_path_mem);
  if (real_path.size() <= kJsonSuffixSize || real_path.find(kJsonSuffix) != real_path.size() - kJsonSuffixSize) {
    MS_LOG(INFO) << "Graph tiling lib file path `" << file_path << "` is invalid.";
    return false;
  }

  std::ifstream fin(real_path);
  nlohmann::json slice_info_json;
  try {
    fin >> slice_info_json;
  } catch (...) {
    MS_LOG(WARNING) << "Parse graph tiling lib file `" << file_path << "` failed, please check the file content.";
    return false;
  }
  return LoadFromJson(slice_info_json);
}

void FFTSKnowledgeLib::AddNodesInfo(const std::vector<FFTSNodeInfo> &nodes_info) {
  for (const auto &node_info : nodes_info) {
    SetNodeInfo(node_info.node_name, node_info);
  }
}

void FFTSKnowledgeLib::SetNodeInfo(const std::string &node_name, const FFTSNodeInfo &node_info) {
  if (nodes_info_map_.count(node_name) != 0) {
    nodes_lib_map_.erase(nodes_info_map_[node_name].node_id);
  }
  nodes_lib_map_[node_info.node_id] = node_info;
  nodes_info_map_[node_name] = node_info;
}

bool FFTSKnowledgeLib::GetNodeInfo(const std::string &node_name, FFTSNodeInfo *node_info) const {
  if (nodes_info_map_.find(node_name) == nodes_info_map_.end()) {
    return false;
  }
  *node_info = nodes_info_map_.at(node_name);
  return true;
}

void FFTSKnowledgeLib::UpdateNodeInfoMap(const HashGraphPtr &hash_graph) {
  MS_EXCEPTION_IF_NULL(hash_graph);
  nodes_info_map_.clear();
  libname_node_map_.clear();
  for (const auto &node_lib : nodes_lib_map_) {
    CNodePtr node;
    if (hash_graph->GetNodeByHashValue(node_lib.first, &node)) {
      nodes_info_map_.emplace(node->fullname_with_scope(), node_lib.second);
      libname_node_map_.emplace(node_lib.second.node_name, node);
    }
  }
}

AnfNodePtr FFTSKnowledgeLib::GetNodeByLibName(const std::string &node_name_in_lib) const {
  if (libname_node_map_.find(node_name_in_lib) == libname_node_map_.end()) {
    return nullptr;
  }
  return libname_node_map_.at(node_name_in_lib);
}
}  // namespace opt
}  // namespace mindspore
