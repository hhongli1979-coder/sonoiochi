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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_JIT_TOP_GRAPH_RESOURCE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_JIT_TOP_GRAPH_RESOURCE_H_

#include <string>
#include <map>
#include <unordered_map>
#include <memory>
#include <utility>
#include <vector>

#include "pipeline/jit/resource.h"
#include "cycle_breaker/cycle_breaker_mgr.h"

namespace mindspore {
namespace pipeline {

// TopGraphResource used to manager the resources of one TopGraph
class TopGraphResource : public Resource {
 public:
  explicit TopGraphResource(const py::object &obj = py::none()) : Resource(obj) {
    master_thread_id = std::this_thread::get_id();
    CycleBreakerMgr::RegisterTopRes(this);
  }
  ~TopGraphResource() override {
    Clean();
    CycleBreakerMgr::UnregisterTopRes(this);
  }
  void Clean() override;
  static std::shared_ptr<TopGraphResource> GenOneTopResource(const py::object &obj = py::none()) {
    cur_top_resource_ = std::make_shared<TopGraphResource>(obj);
    return cur_top_resource_;
  }
  static std::shared_ptr<TopGraphResource> cur_top_resource() { return cur_top_resource_; }

  static void ClearTopRes() { cur_top_resource_ = nullptr; }

  static void TraceEvalCNodeEnter(const abstract::AnfNodeConfigPtr &node_config);

  static void TraceEvalCNodeLeave();

  static void TraceGraphEvalEnter(const abstract::AnalysisContextPtr &context, const abstract::AnfNodeConfigPtr &node);

  static void TraceGraphEvalLeave(const abstract::AnalysisContextPtr &context);

  static void GetEvalGraphStackInfo();

  static void GetNodeEvalStackInfo(std::ostringstream &oss);

  static AnfNodePtr GetTopCNodeOfStack();

  static void CacheObjectValue(const std::string &obj_key, const ValuePtr &data);
  static bool GetObjectValue(const std::string &obj_key, ValuePtr *const data);
  static void SetObjGraphValue(const std::string &obj_key, const FuncGraphPtr &data);
  static const std::unordered_map<std::string, std::vector<FuncGraphPtr>> &GetObjGraphs();
  static void CachePy2MSClass(const std::string &py_cls_key, const ClassPtr &ms_cls);
  static ClassPtr GetMSClass(const std::string &py_cls_key);

 private:
  // Trace the cnode infer debug info
  std::map<std::thread::id, TraceCNodeEvalStack> cnode_debug_stack_;
  // Trace the graph evaluator stack
  std::map<std::thread::id, TraceGraphEvalStack> graph_infer_stack_;

  // cache for data_convert
  std::unordered_map<std::string, ValuePtr> object_map_;
  std::unordered_map<std::string, std::vector<FuncGraphPtr>> object_graphs_map_;

  std::unordered_map<std::string, ClassPtr> py2ms_class_map_;

  std::mutex mutex_trace_stack_;
  std::thread::id master_thread_id;
  static std::shared_ptr<TopGraphResource> cur_top_resource_;
};

}  // namespace pipeline
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_JIT_TOP_GRAPH_RESOURCE_H_
