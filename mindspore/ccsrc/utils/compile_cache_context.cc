/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "include/common/utils/compile_cache_context.h"
#include "include/common/debug/common.h"
#include "utils/ms_context.h"
#include "utils/log_adapter.h"

namespace mindspore {
bool CompileCacheEnable() {
  auto enable = mindspore::MsContext::GetInstance()->get_param<bool>(mindspore::MS_CTX_ENABLE_COMPILE_CACHE);
  if (!enable) {
    const auto &env_enable = mindspore::common::GetEnv(mindspore::kCompilerCacheEnable);
    enable = !env_enable.empty() && env_enable == "1";
  }
  return enable;
}

CompileCacheContext &CompileCacheContext::GetInstance() noexcept {
  static CompileCacheContext instance{};
  return instance;
}

AnfNodePtr CompileCacheContext::FindFrontNodeByFrontName(const std::string &name) const {
  auto iter = front_name_to_front_node_.find(name);
  if (iter != front_name_to_front_node_.end()) {
    return iter->second;
  }
  MS_LOG(WARNING) << "Find front node by name failed, name : " << name << ".";
  return nullptr;
}

void CompileCacheContext::InsertFrontNameToFrontNode(const std::string &name, const AnfNodePtr &node) {
  MS_LOG(DEBUG) << "Insert front node,  name : " << name << ", node : " << node->DebugString() << ".";
  if (front_name_to_front_node_.count(name) != 0 && !node->isa<ValueNode>() && !node->isa<Parameter>()) {
    MS_LOG(WARNING) << "Found duplicate front node : " << front_name_to_front_node_[name]->DebugString() << ".";
  }
  front_name_to_front_node_[name] = node;
}

AnfNodePtr CompileCacheContext::FindBackNodeByBackName(const std::string &name) const {
  auto iter = back_name_to_back_node_.find(name);
  if (iter != back_name_to_back_node_.end()) {
    return iter->second;
  }
  MS_LOG(WARNING) << "Find back node by name failed, name : " << name << ".";
  return nullptr;
}

void CompileCacheContext::InsertBackNameToBackNode(const std::string &name, const AnfNodePtr &node) {
  MS_LOG(DEBUG) << "Insert back node, name : " << name << ", node : " << node->DebugString() << ".";
  if (back_name_to_back_node_.count(name) != 0 && !node->isa<ValueNode>() && !node->isa<Parameter>()) {
    MS_LOG(WARNING) << "Found duplicate back node : " << back_name_to_back_node_[name]->DebugString() << ".";
  }
  back_name_to_back_node_[name] = node;
}

void CompileCacheContext::SetFusionOpBuildInfoFlag(bool fusion_op_build_info_flag) {
  fusion_op_build_info_flag_ = fusion_op_build_info_flag;
}

void CompileCacheContext::SetChildGraphs(const std::vector<FuncGraphPtr> &child_graphs) {
  child_graphs_ = child_graphs;
}
std::string GetCompileCacheDir() {
  static const std::string user_defined_path = Common::GetUserDefineCachePath();
  static const uint32_t rank_id = IsStandAlone() ? 0 : GetRank();
  static const std::string compile_cache_dir = user_defined_path + "rank_" + std::to_string(rank_id);
  return compile_cache_dir;
}

std::string GetGraphCacheDir() { return GetCompileCacheDir() + "/" + kGraphCacheSubDir; }

std::string CompileCacheContext::GetBackendCompileCachePathWithoutExtension(const std::string &graph_string) const {
  return GetGraphCacheDir() + "/" + kBackendCompileCacheFileName + "_" + graph_string;
}

std::string CompileCacheContext::GetBackendGraphCachePath(const FuncGraphPtr &front_graph) const {
  auto iter = front_graph_to_backend_graph_cache_path_.find(front_graph);
  if (iter != front_graph_to_backend_graph_cache_path_.end()) {
    return iter->second;
  }
  return "";
}

void CompileCacheContext::InsertBackendGraphCachePath(const FuncGraphPtr &front_graph, const std::string &path) {
  front_graph_to_backend_graph_cache_path_[front_graph] = path;
}

void CompileCacheContext::AddBackendGraphToFrontendGraph(const FuncGraphPtr &backend_graph, FuncGraph *frontend_graph) {
  MS_LOG(DEBUG) << "AddBackendGraphToFrontendGraph backend_graph : " << backend_graph
                << ", frontend_graph : " << frontend_graph << ".";
  backend_graph_to_frontend_graph_[backend_graph] = frontend_graph;
}

FuncGraph *CompileCacheContext::GetFrontendGraphByBackendGraph(const FuncGraphPtr &graph) const {
  auto iter = backend_graph_to_frontend_graph_.find(graph);
  if (iter != backend_graph_to_frontend_graph_.end()) {
    return iter->second;
  }
  return nullptr;
}

void CompileCacheContext::InsertBackendParamGenFromFrontendParam(const AnfNodePtr &node) {
  (void)(backend_param_gen_from_frontend_param_.insert(node));
}

void CompileCacheContext::PushFullnameIoSizeInfo(const std::string &fullname, const CachedIOSizeInfo &io_size) {
  fullname_io_size[fullname] = io_size;
}

CachedIOSizeInfo CompileCacheContext::GetIOSizeInfo(const std::string &fullname) const {
  auto iter = fullname_io_size.find(fullname);
  if (iter != fullname_io_size.end()) {
    return iter->second;
  }
  return CachedIOSizeInfo();
}

void CompileCacheContext::Clear() {
  front_name_to_front_node_.clear();
  back_name_to_back_node_.clear();
  ClearForSegments();
}

void CompileCacheContext::ClearForSegments() {
  front_graph_ = nullptr;
  use_compile_cache_ = false;
  fusion_op_build_info_flag_ = false;
  child_graphs_.clear();
  backend_graph_to_frontend_graph_.clear();
  fullname_io_size.clear();
  front_graph_to_backend_graph_cache_path_.clear();
  backend_param_gen_from_frontend_param_.clear();
  restricted_scenarios_ = false;
}
}  // namespace mindspore
