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

#include "extendrt/delegate/graph_executor/litert/func_graph_reuse_manager.h"
#include "src/common/common.h"
namespace mindspore {
FuncGraphReuseManager *FuncGraphReuseManager::GetInstance() {
  static FuncGraphReuseManager instance;
  return &instance;
}

FuncGraphPtr FuncGraphReuseManager::GetSharedFuncGraph(
  std::map<std::string, std::map<std::string, std::string>> config_info) {
  auto id = config_info.find(mindspore::lite::kIDs);
  if (id != config_info.end()) {
    if (id->second.find(lite::kRunnerID) != id->second.end()) {
      auto runner_id = id->second[lite::kRunnerID];
      if (all_func_graphs_.find(runner_id) != all_func_graphs_.end()) {
        auto func_graph = all_func_graphs_[runner_id];
        return func_graph;
      }
    } else {
      MS_LOG(ERROR) << "config info not find runner id.";
      return nullptr;
    }
  }
  MS_LOG(INFO) << "can not find model buf in all store function graphs";
  return nullptr;
}

Status FuncGraphReuseManager::StoreFuncGraph(FuncGraphPtr func_graph,
                                             std::map<std::string, std::map<std::string, std::string>> config_info) {
  auto id = config_info.find(lite::kIDs);
  if (id != config_info.end()) {
    if (id->second.find(lite::kRunnerID) != id->second.end()) {
      auto runner_id = id->second[lite::kRunnerID];
      all_func_graphs_[runner_id] = func_graph;
      return kSuccess;
    }
  }
  return kSuccess;
}

void *FuncGraphReuseManager::GetFbModelBuf(size_t *data_size, bool *is_shared_fb_buf,
                                           std::map<std::string, std::map<std::string, std::string>> config_info) {
  auto id = config_info.find(lite::kIDs);
  if (id != config_info.end()) {
    auto item_runner_id = id->second.find(lite::kRunnerID);
    if (item_runner_id != id->second.end()) {
      // get runner id
      auto runner_id = id->second[lite::kRunnerID];
      *is_shared_fb_buf = true;
      if (all_fb_model_buf_.find(runner_id) != all_fb_model_buf_.end()) {
        *data_size = all_fb_model_buf_[runner_id].buf_size;
        return all_fb_model_buf_[runner_id].buf;
      }
    } else {
      MS_LOG(ERROR) << "config info not find runner id, numa id or worker id.";
      return nullptr;
    }
  }
  MS_LOG(INFO) << "can not find model buf in all store Pb model buf";
  return nullptr;
}

Status FuncGraphReuseManager::StoreFbModelBuf(void *model_buf, size_t data_size,
                                              std::map<std::string, std::map<std::string, std::string>> config_info) {
  auto id = config_info.find(lite::kIDs);
  if (id != config_info.end()) {
    auto item_runner_id = id->second.find(lite::kRunnerID);
    if (item_runner_id != id->second.end()) {
      auto runner_id = id->second[lite::kRunnerID];
      ModelBufPair buf = {model_buf, data_size};
      all_fb_model_buf_[runner_id] = buf;
      return kSuccess;
    }
  }
  return kLiteError;
}

void FuncGraphReuseManager::ReleaseSharedFuncGraph(
  std::map<std::string, std::map<std::string, std::string>> config_info) {
  std::string runner_id = "";
  auto id = config_info.find(lite::kIDs);
  if (id != config_info.end()) {
    runner_id = id->second[lite::kRunnerID];
  }
  if (all_func_graphs_.find(runner_id) != all_func_graphs_.end()) {
    MS_LOG(INFO) << "release shared function graph of runner id: " << runner_id;
    all_func_graphs_.erase(runner_id);
  }
  auto fb_model_buf = all_fb_model_buf_[runner_id].buf;
  if (fb_model_buf != nullptr) {
    free(fb_model_buf);
    fb_model_buf = nullptr;
  }
  if (all_fb_model_buf_.find(runner_id) != all_fb_model_buf_.end()) {
    MS_LOG(INFO) << "release shared function graph of runner id: " << runner_id;
    all_fb_model_buf_.erase(runner_id);
  }
}

FuncGraphReuseManager::~FuncGraphReuseManager() {
  all_func_graphs_.clear();
  for (auto &item : all_fb_model_buf_) {
    auto &buf = item.second.buf;
    free(buf);
    buf = nullptr;
  }
  all_fb_model_buf_.clear();
}
}  // namespace mindspore