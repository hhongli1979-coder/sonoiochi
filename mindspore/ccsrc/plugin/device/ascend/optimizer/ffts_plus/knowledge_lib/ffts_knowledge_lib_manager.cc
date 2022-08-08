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
#include <dirent.h>
#include <vector>
#include <string>
#include <memory>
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

void FFTSKnowledgeLibManager::LoadWithPath(const std::string &dir_path) {
  DIR *dir = opendir(common::SafeCStr(dir_path));
  if (dir == 0) {
    MS_LOG(WARNING) << "Can not open directory `" << dir_path << "`.";
    return;
  }

  MS_LOG(INFO) << "Start loading graph tiling libs from " << dir_path;
  struct dirent *filename;
  while ((filename = readdir(dir)) != 0) {
    std::string filename_str(filename->d_name);
    if (filename_str.find(kJsonSuffix) != std::string::npos) {
      auto knowledge_lib = std::make_shared<FFTSKnowledgeLib>();
      if (knowledge_lib->LoadFromFile(dir_path + "/" + filename_str)) {
        knowledge_lib_map_.emplace(knowledge_lib->graph_id(), knowledge_lib);
        MS_LOG(INFO) << "Load lib file [" << filename_str << "] succeed with graph hash id "
                     << knowledge_lib->graph_id();
      } else {
        MS_LOG(INFO) << "Load lib file [" << filename_str << "] failed.";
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
