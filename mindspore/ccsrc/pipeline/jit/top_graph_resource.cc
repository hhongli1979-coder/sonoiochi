/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/top_graph_resource.h"
#include "debug/trace.h"
#include "debug/common.h"

namespace mindspore {
// namespace to support opmap definition
namespace pipeline {
std::shared_ptr<TopGraphResource> TopGraphResource::cur_top_resource_;
void TopGraphResource::Clean() {
  Resource::Clean();
  // clean static variable to prevent from crash. As static variable is released after
  // Python threads is released.
  object_map_.clear();
  object_graphs_map_.clear();
  py2ms_class_map_.clear();
}

void TopGraphResource::TraceEvalCNodeEnter(const abstract::AnfNodeConfigPtr &node_config) {
  MS_EXCEPTION_IF_NULL(cur_top_resource_);
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    std::thread::id cur_thread_id = std::this_thread::get_id();
    cur_top_resource_->cnode_debug_stack_[cur_thread_id].push_back(node_config);
  }
}

void TopGraphResource::TraceEvalCNodeLeave() {
  MS_EXCEPTION_IF_NULL(cur_top_resource_);
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    std::thread::id cur_thread_id = std::this_thread::get_id();
    auto &stack = cur_top_resource_->cnode_debug_stack_[cur_thread_id];
    if (!stack.empty()) {
      stack.pop_back();
    } else {
      MS_LOG(EXCEPTION) << "The cnode_debug_stack of thread " << cur_thread_id << " is empty!";
    }
  }
}

void TopGraphResource::TraceGraphEvalEnter(const abstract::AnalysisContextPtr &context,
                                           const abstract::AnfNodeConfigPtr &node) {
  MS_EXCEPTION_IF_NULL(cur_top_resource_);
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    MS_EXCEPTION_IF_NULL(context);
    std::thread::id cur_thread_id = std::this_thread::get_id();
    cur_top_resource_->graph_infer_stack_[cur_thread_id].push_back(
      std::pair<abstract::AnalysisContextPtr, abstract::AnfNodeConfigPtr>(context, node));
  }
}

void TopGraphResource::TraceGraphEvalLeave(const abstract::AnalysisContextPtr &context) {
  MS_EXCEPTION_IF_NULL(cur_top_resource_);
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    MS_EXCEPTION_IF_NULL(context);
    std::thread::id cur_thread_id = std::this_thread::get_id();
    auto &stack = cur_top_resource_->graph_infer_stack_[cur_thread_id];

    if (stack.empty()) {
      MS_LOG(EXCEPTION) << "The graph_infer_stack of thread " << cur_thread_id << " is empty!";
    }

    if (context != stack.back().first) {
      MS_LOG(EXCEPTION) << "Different context: " << context->func_graph()->ToString() << ", "
                        << stack.back().first->func_graph()->ToString();
    }
    stack.pop_back();
  }
}

std::string GenGraphParamDesc(const FuncGraphPtr &graph, const abstract::AbstractBasePtrList &args_spec_list) {
  MS_EXCEPTION_IF_NULL(graph);
  std::ostringstream oss;
  oss << "graph:" << graph->ToString() << " with args[";
  auto params = graph->parameters();
  if (params.size() < args_spec_list.size()) {
    MS_EXCEPTION(TypeError) << "The size of parameters less than args_spec_list's size.";
  }

  for (size_t i = 0; i < args_spec_list.size(); i++) {
    MS_EXCEPTION_IF_NULL(params[i]);
    MS_EXCEPTION_IF_NULL(args_spec_list[i]);
    oss << params[i]->ToString() << ":<" << args_spec_list[i]->GetAbstractStr() << ">,";
  }
  oss << "]";
  oss << trace::GetDebugInfo(graph->debug_info(), kSourceLineTipDiscard);
  return oss.str();
}

void TopGraphResource::GetEvalGraphStackInfo() {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return;
  }
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    std::thread::id cur_thread_id = std::this_thread::get_id();
    TraceGraphEvalStack &graph_stack = cur_top_resource_->graph_infer_stack_[cur_top_resource_->master_thread_id];
    if (cur_thread_id != cur_top_resource_->master_thread_id) {
      auto &thread_stack = cur_top_resource_->graph_infer_stack_[cur_thread_id];
      graph_stack.insert(graph_stack.end(), thread_stack.begin(), thread_stack.end());
    }
    if (graph_stack.empty()) {
      MS_LOG(INFO) << "Length of analysis graph stack is empty.";
    }
    std::ostringstream oss;
    oss << "\n*******************************graph evaluate stack**********************************";
    oss << std::endl;
    int index = 0;
    for (auto iter = graph_stack.rbegin(); iter != graph_stack.rend(); iter++) {
      auto context = iter->first;
      MS_EXCEPTION_IF_NULL(context);
      auto graph = context->func_graph();
      if (graph == nullptr) {  // Top context.
        continue;
      }
      auto args_spec_list = context->args_spec_list();
      if (graph->parameters().size() < args_spec_list.size()) {
        continue;
      }
      oss << "    #" << index++ << " " << GenGraphParamDesc(graph, args_spec_list) << "\n";
    }
    oss << "\n*************************************************************************************";
    MS_LOG(INFO) << oss.str();
    cur_top_resource_->graph_infer_stack_.clear();
  }
}

std::string GetEvalFailDatPath() {
  std::string path;
  auto ms_om_path = common::GetEnv("MS_OM_PATH");
  if (!ms_om_path.empty()) {
    path = ms_om_path;
  } else {
    path = ".";
  }
  path += "/rank_" + std::to_string(GetRank()) + "/om/analyze_fail.dat";
  // Support "../" in path.
  auto realpath = Common::CreatePrefixPath(path, true);
  if (!realpath.has_value()) {
    MS_EXCEPTION(ValueError) << "Get real path failed. path=" << path;
  }
  return realpath.value();
}

void TopGraphResource::GetNodeEvalStackInfo(std::ostringstream &oss) {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return;
  }
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    MS_LOG(INFO) << "Get graph analysis information begin";
    std::thread::id cur_thread_id = std::this_thread::get_id();
    TraceCNodeEvalStack &stack = cur_top_resource_->cnode_debug_stack_[cur_top_resource_->master_thread_id];
    if (cur_thread_id != cur_top_resource_->master_thread_id) {
      auto &thread_stack = cur_top_resource_->cnode_debug_stack_[cur_thread_id];
      stack.insert(stack.end(), thread_stack.begin(), thread_stack.end());
    }
    if (stack.empty()) {
      MS_LOG(INFO) << "Length of analysis information stack is empty.";
      return;
    }
    oss << "\nThe function call stack";
#ifndef ENABLE_SECURITY
    std::string file_name = GetEvalFailDatPath();
    trace::AnalyzeFailExporter exporter;
    auto ret = exporter.ExportFuncGraph(file_name, stack);
    if (ret) {
      oss << " (See file '" << file_name << "' for more details)";
    }
#endif
    oss << ":\n";

    int index = 0;
    std::string last_location_info = "";
    for (size_t i = 0; i < stack.size(); ++i) {
      auto node_config = stack[i];
      MS_EXCEPTION_IF_NULL(node_config);
      auto cnode = dyn_cast<CNode>(node_config->node());
      if (cnode == nullptr) {
        MS_LOG(DEBUG) << "CNode of elements[" << i << "] is nullptr.";
        continue;
      }

      auto debug_info = cnode->debug_info();
      auto this_location_info = trace::GetDebugInfo(debug_info, std::string(""));
      if (this_location_info.empty() || this_location_info == last_location_info) {
        continue;
      }

      last_location_info = this_location_info;
      oss << "# " << index++ << " " << this_location_info;
    }

    cur_top_resource_->cnode_debug_stack_.clear();
    MS_LOG(INFO) << "Get graph analysis information *end*";
  }
}

AnfNodePtr TopGraphResource::GetTopCNodeOfStack() {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> lock_stack(cur_top_resource_->mutex_trace_stack_);
    std::thread::id cur_thread_id = std::this_thread::get_id();
    auto &thread_stack = cur_top_resource_->cnode_debug_stack_[cur_thread_id];
    return thread_stack.empty() ? nullptr : thread_stack.back()->node();
  }
}

void TopGraphResource::CacheObjectValue(const std::string &obj_key, const ValuePtr &data) {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return;
  }
  cur_top_resource_->object_map_[obj_key] = data;
}
bool TopGraphResource::GetObjectValue(const std::string &obj_key, ValuePtr *const data) {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return false;
  }
  auto iter = cur_top_resource_->object_map_.find(obj_key);
  if (iter != cur_top_resource_->object_map_.end()) {
    *data = iter->second;
    return true;
  }
  return false;
}

void TopGraphResource::SetObjGraphValue(const std::string &obj_key, const FuncGraphPtr &data) {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return;
  }
  cur_top_resource_->object_graphs_map_[obj_key].push_back(data);
  MS_LOG(DEBUG) << "Set func graph size:" << cur_top_resource_->object_graphs_map_.size();
}

const std::unordered_map<std::string, std::vector<FuncGraphPtr>> &TopGraphResource::GetObjGraphs() {
  MS_EXCEPTION_IF_NULL(cur_top_resource_);
  MS_LOG(DEBUG) << "Obj size:" << cur_top_resource_->object_graphs_map_.size();
  return cur_top_resource_->object_graphs_map_;
}
void TopGraphResource::CachePy2MSClass(const std::string &py_cls_key, const ClassPtr &ms_cls) {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return;
  }
  cur_top_resource_->py2ms_class_map_[py_cls_key] = ms_cls;
}
ClassPtr TopGraphResource::GetMSClass(const std::string &py_cls_key) {
  if (cur_top_resource_ == nullptr) {
    MS_LOG(WARNING) << "Calling function " << __FUNCTION__ << " before top_resource_ set, no valid cache.";
    return nullptr;
  }
  auto iterator = cur_top_resource_->py2ms_class_map_.find(py_cls_key);
  if (iterator != cur_top_resource_->py2ms_class_map_.end()) {
    return iterator->second;
  }
  return nullptr;
}
}  // namespace pipeline
}  // namespace mindspore
