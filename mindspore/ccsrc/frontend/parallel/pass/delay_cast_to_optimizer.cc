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

#include "frontend/parallel/pass/delay_cast_to_optimizer.h"
#include <list>
#include <memory>
#include <string>
#include <vector>
#include <set>
#include <map>
#include "ir/func_graph.h"
#include "include/common/utils/utils.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "frontend/optimizer/optimizer.h"

namespace mindspore {
namespace parallel {
namespace {
struct Pattern1 {
  CNodePtr cast;
  CNodePtr select;
  CNodePtr real_div;
  size_t replace_idx;  // is ori_real_div id;
  explicit Pattern1(CNodePtr a, CNodePtr b, CNodePtr c, size_t d) : cast(a), select(b), real_div(c), replace_idx(d) {}
};
}  // namespace
using pattern1 = struct Pattern1;

// Partial
bool IsOptimizerGraphNode(const AnfNodePtr &anode, FuncGraphPtr *opt_graph) {
  if (IsPrimitiveCNode(anode, prim::kPrimPartial)) {
    auto partial = anode->cast<CNodePtr>();
    if (!IsValueNode<FuncGraph>(partial->input(1))) {
      return false;
    }
    *opt_graph = GetValueNode<FuncGraphPtr>(partial->input(1));
    if ((*opt_graph)->has_flag(FUNC_GRAPH_FLAG_OPTIMIZER_STAGE)) {
      return true;
    }
  }
  return false;
}

// a = cast()
// b = select()
// anode = real_div(a, b)
void TryMatchPattern1(const AnfNodePtr &anode, size_t i, std::vector<Pattern1> *patterns,
                      std::set<AnfNodePtr> *select_set) {
  if (!IsPrimitiveCNode(anode, prim::kPrimRealDiv)) {
    return;
  }
  auto real_div = anode->cast<CNodePtr>();
  auto input1 = real_div->input(1);  // cast
  auto input2 = real_div->input(2);  // select
  if (IsPrimitiveCNode(input1, prim::kPrimCast) && IsPrimitiveCNode(input2, prim::kPrimSelect)) {
    auto cast = input1->cast<CNodePtr>();
    auto select = input2->cast<CNodePtr>();
    pattern1 p1(cast, select, real_div, i);
    (void)patterns->push_back(p1);
    (void)select_set->insert(input2);
  }
}

void UpdatePartialInput(const std::shared_ptr<FuncGraphManager> &manager, const FuncGraphPtr &opt_graph,
                        const std::vector<Pattern1> &patterns, const std::set<AnfNodePtr> &select_set,
                        CNodePtr *partial, std::map<AnfNodePtr, ParameterPtr> *parameter_map) {
  auto opt_manager = opt_graph->manager();
  MS_EXCEPTION_IF_NULL(opt_manager);
  for (auto &pattern : patterns) {
    auto real_div = pattern.real_div;
    auto cast = pattern.cast;
    auto node_users = manager->node_users()[real_div];
    for (auto user : node_users) {
      manager->SetEdge(user.first, user.second, cast->input(1));
    }
  }

  auto partial_inputs = (*partial)->inputs();
  std::vector<AnfNodePtr> new_partial_inputs;
  new_partial_inputs.insert(new_partial_inputs.end(), partial_inputs.begin(), partial_inputs.end());
  auto parameters = opt_graph->parameters();
  std::vector<AnfNodePtr> new_parameters;
  new_parameters.insert(new_parameters.end(), parameters.begin(), parameters.end());
  for (auto select : select_set) {
    new_partial_inputs.push_back(select);
    auto param = std::make_shared<Parameter>(opt_graph);
    param->set_abstract(select->abstract());
    new_parameters.push_back(param);
    (void)parameter_map->try_emplace(select, param);
  }
  (*partial)->set_inputs(new_partial_inputs);
  opt_manager->SetParameters(opt_graph, new_parameters);
}

void CreatePatternNodesInOptGraph(const FuncGraphPtr &opt_graph, const std::vector<Pattern1> &patterns,
                                  const std::map<AnfNodePtr, ParameterPtr> &parameter_map) {
  auto opt_manager = opt_graph->manager();
  MS_EXCEPTION_IF_NULL(opt_manager);
  auto parameters = opt_graph->parameters();
  for (auto pattern : patterns) {
    auto ori_cast = pattern.cast;
    auto input_idx = pattern.replace_idx - 2;  // partial idx has 2 offset with opt graph parameters
    auto new_cast_input = parameters[input_idx];
    new_cast_input->set_abstract(ori_cast->input(1)->abstract());
    std::vector<AnfNodePtr> cast_input{NewValueNode(prim::kPrimCast), new_cast_input};
    auto new_cast = opt_graph->NewCNode(cast_input);
    new_cast->CloneCNodeInfo(ori_cast);
    auto select_parameter = parameter_map.at(pattern.select);
    std::vector<AnfNodePtr> real_div_input{NewValueNode(prim::kPrimRealDiv), new_cast, select_parameter};
    auto new_real_div = opt_graph->NewCNode(real_div_input);
    new_real_div->CloneCNodeInfo(pattern.real_div);
    auto node_users = opt_manager->node_users()[new_cast_input];
    for (auto user : node_users) {
      opt_manager->SetEdge(user.first, user.second, new_real_div);
    }
  }
}

void DelayCastToOptimizer(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  AnfNodePtr ret = graph->get_return();
  std::vector<AnfNodePtr> origin_nodes_topological = DeepScopedGraphSearch(ret);
  for (auto &anode : origin_nodes_topological) {
    FuncGraphPtr opt_graph;
    if (IsOptimizerGraphNode(anode, &opt_graph)) {
      MS_LOG(INFO) << "partial node to optimizer " << anode->fullname_with_scope();
      MS_EXCEPTION_IF_NULL(opt_graph);
      auto opt_manager = opt_graph->manager();
      MS_EXCEPTION_IF_NULL(opt_manager);
      auto partial = anode->cast<CNodePtr>();
      std::vector<Pattern1> patterns;
      std::set<AnfNodePtr> select_set;
      for (size_t i = 2; i < partial->inputs().size(); ++i) {
        auto partial_input = partial->input(i);
        TryMatchPattern1(partial_input, i, &patterns, &select_set);
      }
      std::map<AnfNodePtr, ParameterPtr> parameter_map;
      UpdatePartialInput(manager, opt_graph, patterns, select_set, &partial, &parameter_map);
      CreatePatternNodesInOptGraph(opt_graph, patterns, parameter_map);
      return;
    }
  }
}
}  // namespace parallel
}  // namespace mindspore
