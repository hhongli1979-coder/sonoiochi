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

#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib_manager.h"
#include <vector>
#include <string>
#include <dirent.h>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/match/exact_match/hash_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"

namespace mindspore {
namespace opt {
FFTSKnowledgeLibManager &FFTSKnowledgeLibManager::GetInstance() {
  static FFTSKnowledgeLibManager instance{};
  instance.Load();
  return instance;
}

// TODO: deleted
void FFTSKnowledgeLibManager::LoadStub() {
  FFTSKnowledgeLibPtr test = std::make_shared<FFTSKnowledgeLib>("convrelu");
  size_t graph_id = std::stoul("394590069716394394");
  // size_t graph_id = std::stoul("14228869973019074669");
  test->set_graph_id(graph_id);
  FFTSNodeInfo conv_info;
  conv_info.core_num = {2};
  conv_info.cut_type = {0};
  conv_info.cut_value = {2};
  conv_info.ffts_mode = 2;
  conv_info.scope_id = 2;
  conv_info.node_id = std::stoul("4218518117463134775");
  // conv_info.node_id = std::stoul("8281125627457383030");
  conv_info.node_name = "Default/conv2d-Conv2d/Conv2D-op1";
  conv_info.window_size = 2;
  // FFTSNodeInfo cast_info;
  // cast_info.core_num = {2};
  // cast_info.cut_type = {0};
  // cast_info.cut_value = {2};
  // cast_info.ffts_mode = 2;
  // cast_info.scope_id = 2;
  // cast_info.node_id = std::stoul("11644460108730255611");
  // cast_info.node_name = "Default/conv2d-Conv2d/Cast-op73";
  // cast_info.window_size = 2;
  FFTSNodeInfo relu_info;
  relu_info.core_num = {2};
  relu_info.cut_type = {0};
  relu_info.cut_value = {2};
  relu_info.ffts_mode = 2;
  relu_info.scope_id = 2;
  relu_info.node_id = std::stoul("15071791097649633591");
  relu_info.node_name = "Default/ReLU-op2";
  relu_info.window_size = 2;
  test->SetNodeInfo("Default/conv2d-Conv2d/Conv2D-op43", conv_info);
  // test->SetNodeInfo(cast_info.node_name, cast_info);
  test->SetNodeInfo("Default/ReLU-op44", relu_info);

  knowledge_lib_map_.emplace(graph_id, test);
}

void FFTSKnowledgeLibManager::LoadWithPath(const std::string &dir_path) {
  DIR *dir = opendir(common::SafeCStr(dir_path));
  if (dir == 0) {
    MS_LOG(WARNING) << "Can not open directory `" << dir_path << "`.";
    return;
  }

  MS_LOG(INFO) << "Load graph tiling libs from " << dir_path;
  struct dirent *filename;
  while ((filename = readdir(dir)) != 0) {
    std::string filename_str(filename->d_name);
    if (filename_str.find(kJsonSuffix) != std::string::npos) {
      auto knowledge_lib = std::make_shared<FFTSKnowledgeLib>();
      if (knowledge_lib->LoadFromFile(dir_path + "/" + filename_str)) {
        knowledge_lib_map_.emplace(knowledge_lib->graph_id(), knowledge_lib);
      }
    }
  }
}

void FFTSKnowledgeLibManager::Load() {
  if (!knowledge_lib_map_.empty()) {
    // already loaded, return
    return;
  }

  auto default_path = GetDefaultLibDirPath();
  if (default_path.has_value()) {
    LoadWithPath(default_path.value());
  }
  auto custom_path = GetCustomLibDirPath();
  if (custom_path.has_value()) {
    LoadWithPath(custom_path.value());
  }
}

bool FFTSKnowledgeLibManager::Query(const KernelGraphPtr &graph, FFTSKnowledgeLibPtr *knowledge_lib, MatchMode) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(knowledge_lib);

  auto hash_graph = std::make_shared<HashGraph>(graph);
  hash_graph->DebugHashValue();
  auto graph_id = hash_graph->Hash();
  if (knowledge_lib_map_.find(graph_id) == knowledge_lib_map_.end()) {
    return false;
  }
  *knowledge_lib = knowledge_lib_map_[graph_id];
  (*knowledge_lib)->UpdateNodeInfoMap(hash_graph);
  return true;
}
}  // namespace opt
}  // namespace mindspore