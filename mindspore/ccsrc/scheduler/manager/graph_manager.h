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

#ifndef MINDSPORE_CCSRC_SCHEDULER_GRAPH_MANAGER_H_
#define MINDSPORE_CCSRC_SCHEDULER_GRAPH_MANAGER_H_

#include <map>
#include <string>
#include <memory>
#include "vm/backend.h"
#include "pipeline/jit/resource.h"
#include "scheduler/manager/graph_split.h"

namespace mindspore {
namespace scheduler {

class GraphManager {
 public:
  static GraphManager *GetInstance() {
    static GraphManager manager;
    return &manager;
  }
  // split graph, according to hardware information
  void SplitGraph(const ResourcePtr &res, GraphSplitPolicy policy = kSimpleSplitPolicy);

  std::map<std::string, FuncGraphPtr> GetGraphs() const { return graphs_; }
  FuncGraphPtr GetGraph(const std::string &id) const;

 private:
  // support multi split strategy
  GraphSplitPtr graph_split_{nullptr};
  // include all subgraph, key: group_device_id, value: FuncGraph
  std::map<std::string, FuncGraphPtr> graphs_;
};

}  // namespace scheduler
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_SCHEDULER_GRAPH_MANAGER_H_
