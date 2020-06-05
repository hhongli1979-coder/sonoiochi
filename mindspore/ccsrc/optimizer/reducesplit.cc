/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "optimizer/reducesplit.h"
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <set>
#include <map>
#include <queue>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fstream>
#include "graph/attr_value.h"
#include "common/utils.h"
#include "debug/anf_ir_dump.h"
#include "debug/info.h"
#include "device/kernel_info.h"
#include "ir/anf.h"
#include "ir/base.h"
#include "ir/func_graph.h"
#include "ir/manager.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "optimizer/irpass.h"
#include "parallel/ops_info/ops_utils.h"
#include "session/anf_runtime_algorithm.h"
#include "utils/base_ref.h"
#include "operator/ops.h"
#include "utils/convert_utils.h"
#include "utils/log_adapter.h"
#include "pipeline/pipeline.h"
#include "pipeline/action.h"
#include "utils/utils.h"

namespace mindspore {
namespace opt {

namespace rsp {

std::fstream RSP_LOG("./reducesplit.log", std::ios::app | std::ios::out);

typedef std::vector<AnfNodePtr> AnfPtrArray;
typedef std::vector<CNodePtr> CNPtrArray;
typedef session::AnfRuntimeAlgorithm Alg;

inline void TraversalFuncGraphFromCNode(const CNodePtr &cnode, std::function<void(AnfNodePtr &)> callback) {
  std::unordered_set<AnfNodePtr> visited;
  std::queue<AnfNodePtr> que;
  que.push(cnode);
  visited.insert(cnode);
  while (!que.empty()) {
    auto ft_node = que.front();
    que.pop();
    callback(ft_node);
    if (!ft_node->isa<CNode>()) continue;
    auto ft_cnode = ft_node->cast<CNodePtr>();
    for (size_t i = 0; i < ft_cnode->inputs().size(); ++i) {
      auto in_node = ft_cnode->input(i);
      if (visited.count(in_node) == 0) {
        que.push(in_node);
        visited.insert(in_node);
      }
    }
  }
}

// Visited echo AnfNode once, can use callback do the job on the AnfNode
inline void TraversalFuncGraph(const FuncGraphPtr &root, std::function<void(AnfNodePtr &)> callback) {
  TraversalFuncGraphFromCNode(root->get_return(), callback);
}

class AreaGraph;

class Area {
 public:
  typedef std::shared_ptr<Area> AreaPtr;
  typedef std::weak_ptr<Area> AreaWtr;
  explicit Area(const AnfPtrArray &anf_arr) {
    nodes_.insert(anf_arr.begin(), anf_arr.end());
    for (auto &node : anf_arr) {
      if (!node->isa<CNode>()) continue;
      auto cnode = node->cast<CNodePtr>();
      for (auto in_node : cnode->inputs()) {
        auto it = nodes_.find(in_node);
        if (it == nodes_.end()) spy_cnodes_.insert(node);
      }
    }
  }

  friend AreaGraph;

 private:
  // nodes in this area
  std::unordered_set<AnfNodePtr> nodes_;
  // if a node output used by other Area's nodes, call it traitor
  std::set<AnfNodePtr> traitor_nodes_;
  // if a node inputs use other Area's nodes output, call it spy
  std::set<AnfNodePtr> spy_cnodes_;
};

class AreaGraph {
 public:
  typedef std::shared_ptr<AreaGraph> AreaGraphPtr;

  // try to create from grouped nodes, if failed return nullptr;
  static AreaGraphPtr MakeAreaGraph(const std::vector<vector<AnfNodePtr>> &node_groups) {
    AreaGraph *area_graph_ptr = new (std::nothrow) AreaGraph(node_groups);
    if (!area_graph_ptr) return nullptr;
    auto area_graph = std::shared_ptr<AreaGraph>(area_graph_ptr);
    if (!area_graph->TopologicalSort()) return nullptr;
    return area_graph;
  }

  // this function will create main function cnode, and have preliminary
  // dependencies.
  void AutoTuplePacking(std::vector<CNodePtr> *main_cnodes, const FuncGraphPtr &main_func_graph) {
    main_cnodes->clear();
    main_cnodes->resize(areas_.size(), nullptr);
    std::unordered_map<AnfNodePtr, size_t> nodes_local_tuple_index_mapping;
    for (auto index : topo_sort_) {
      RSP_LOG << "index: " << index << std::endl;
      auto &current_area = areas_[index];
      std::unordered_map<AnfNodePtr, ParameterPtr> outside_node_param_map;
      for (auto node : current_area.spy_cnodes_) {
        auto self_id = node_area_map_s[node];
        auto cnode = node->cast<CNodePtr>();
        for (size_t i = 1; i < cnode->inputs().size(); ++i) {
          AnfNodePtr in_node = cnode->input(i);
          auto nbr_id = node_area_map_s[in_node];
          // use self area nodes as input, not process this.
          if (self_id == nbr_id) continue;

          auto it = outside_node_param_map.find(in_node);
          if (it == outside_node_param_map.end()) {
            auto new_param = std::make_shared<Parameter>(nullptr);
            cnode->set_input(i, new_param);
            outside_node_param_map.insert(std::make_pair(in_node, new_param));
            current_area.nodes_.insert(new_param);
          } else {
            cnode->set_input(i, it->second);
          }
        }
      }
      current_area.spy_cnodes_.clear();
      std::vector<AnfNodePtr> create_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
      size_t tuple_ind = 0;
      for (auto &&node : current_area.traitor_nodes_) {
        create_tuple_inputs.push_back(node);
        nodes_local_tuple_index_mapping.insert(std::make_pair(node, tuple_ind++));
      }

      if (create_tuple_inputs.size() == 1) create_tuple_inputs.clear();

      current_area.traitor_nodes_.clear();
      // if op is not the last in the topo sort.
      if (!create_tuple_inputs.empty()) {
        auto create_tuple_cnode = std::make_shared<CNode>(create_tuple_inputs, std::make_shared<FuncGraph>());
        current_area.nodes_.insert(create_tuple_cnode);
        std::vector<AnfNodePtr> return_cnode_inputs = {NewValueNode(prim::kPrimReturn), create_tuple_cnode};
        auto return_cnode = std::make_shared<CNode>(return_cnode_inputs, std::make_shared<FuncGraph>());
        current_area.nodes_.insert(return_cnode);
      }
      std::unordered_map<ParameterPtr, AnfNodePtr> param_areas_map;
      for (auto &&elem : outside_node_param_map) param_areas_map.insert(std::make_pair(elem.second, elem.first));

      auto sub_func_graph = std::make_shared<FuncGraph>();
      std::vector<AnfNodePtr> main_cnode_inputs = {NewValueNode(sub_func_graph)};
      for (auto &&node : current_area.nodes_) {
        if (node->isa<Parameter>()) {
          auto param = node->cast<ParameterPtr>();
          auto it = param_areas_map.find(param);
          if (it != param_areas_map.end()) {
            int nbr = this->node_area_map_s[it->second];
            std::vector<AnfNodePtr> get_tuple_main_cnode_inputs = {
              NewValueNode(prim::kPrimTupleGetItem), (*main_cnodes)[nbr],
              NewValueNode(SizeToInt(nodes_local_tuple_index_mapping[it->second]))};
            main_cnode_inputs.push_back(main_func_graph->NewCNode(get_tuple_main_cnode_inputs));
            sub_func_graph->add_parameter(param);
          }
        }
        if (node->isa<CNode>() && IsPrimitiveCNode(node, prim::kPrimReturn))
          sub_func_graph->set_return(node->cast<CNodePtr>());
      }
      (*main_cnodes)[index] = main_func_graph->NewCNode(main_cnode_inputs);
    }

    std::vector<CNodePtr> main_cnodes_sorted;

    std::transform(topo_sort_.begin(), topo_sort_.end(), std::back_inserter(main_cnodes_sorted),
                   [&main_cnodes](const size_t index) { return (*main_cnodes)[index]; });

    main_cnodes->swap(main_cnodes_sorted);
  }

 private:
  explicit AreaGraph(const std::vector<std::vector<AnfNodePtr>> &node_groups)
      : areas_(), nbr_mat_(), topo_sort_(), node_area_map_s() {
    for (auto &&nodes : node_groups) {
      size_t index = areas_.size();
      areas_.emplace_back(nodes);
      for (auto &&node : nodes) node_area_map_s.insert(std::make_pair(node, index));
    }
    nbr_mat_ = std::vector<std::vector<int>>(areas_.size(), std::vector<int>(areas_.size(), 0));
    for (auto &&area : areas_) {
      for (auto &&node : area.spy_cnodes_) {
        auto cnode = node->cast<CNodePtr>();
        size_t ord = node_area_map_s[node];

        for (auto &&in_node : cnode->inputs()) {
          size_t ind = node_area_map_s[in_node];
          if (ord == ind) continue;
          areas_[ind].traitor_nodes_.insert(in_node);
          nbr_mat_[ind][ord] = 1;
        }
      }
    }

    // for debug
    for (auto area : areas_) {
      RSP_LOG << "nodes---" << std::endl;
      for (auto node : area.nodes_) RSP_LOG << node->ToString() << std::endl;
      RSP_LOG << "spy---" << std::endl;
      for (auto node : area.spy_cnodes_) RSP_LOG << node->ToString() << std::endl;
      RSP_LOG << "traitor--" << std::endl;
      for (auto node : area.traitor_nodes_) RSP_LOG << node->ToString() << std::endl;
    }
    RSP_LOG.flush();
    //
  }
  // Topological sort, if have directed cycle,will return false.
  bool TopologicalSort() {
    topo_sort_.clear();
    auto nbr_mat_copy = nbr_mat_;
    for (auto y : nbr_mat_copy) {
      for (auto x : y) {
        RSP_LOG << x << " ";
      }
      RSP_LOG << std::endl;
    }

    while (true) {
      bool is_find = false;

      for (auto y : nbr_mat_copy) {
        for (auto x : y) {
          RSP_LOG << x << " ";
        }
        RSP_LOG << std::endl;
      }

      for (size_t i = 0; i < nbr_mat_copy.size(); ++i) {
        int x = 0;
        for (size_t j = 0; j < nbr_mat_copy.size(); ++j) {
          x |= nbr_mat_copy[j][i];
        }
        if (x == 0) {
          is_find = true;
          topo_sort_.push_back(i);
          nbr_mat_copy[i] = std::vector<int>(nbr_mat_copy.size(), 0);
          nbr_mat_copy[i][i] = 1;
          break;
        }
      }

      if (!is_find) {
        topo_sort_.clear();
        return false;
      }

      if (topo_sort_.size() == areas_.size()) break;
    }

    return true;
  }
  // areas in the Graph
  std::vector<Area> areas_;
  // adjacency matrix
  std::vector<std::vector<int>> nbr_mat_;
  // Topological sorting
  std::vector<size_t> topo_sort_;
  // AnfNode to Area Mapping, value we use areas_'s index.
  std::unordered_map<AnfNodePtr, size_t> node_area_map_s;
};

class FuncGraphDecompose {
 public:
  typedef std::shared_ptr<FuncGraphDecompose> FuncGraphDecomposePtr;
  typedef std::function<void(const FuncGraphPtr &, CNPtrArray &)> PickFunc;

  FuncGraphPtr Decompose() {
    RSP_LOG << "gen param map" << std::endl;
    GenParamMap();
    RSP_LOG << "gen param end" << std::endl;
    std::vector<std::vector<AnfNodePtr>> node_groups;
    RSP_LOG << "group start" << std::endl;
    Grouping(&node_groups);
    RSP_LOG << "group end" << std::endl;
    if (node_groups.size() <= 1) return main_root_;

    static int my_index = 0;  // add for test
    Alg::GetCNodeFuncGraphPtr(main_cnode_)->DumpFuncGraph(std::to_string(++my_index) + "_decompose_bng");
    auto graph_manager = main_root_->manager();
    auto area_graph = AreaGraph::MakeAreaGraph(node_groups);
    if (!area_graph) return nullptr;
    CNPtrArray main_cnodes;
    area_graph->AutoTuplePacking(&main_cnodes, main_root_);
    // copy crossed

    int test_index = 0;
    for (auto cnode : main_cnodes) {
      std::map<ParameterPtr, ParameterPtr> old_param_copyed_param_map;
      auto sub_func_graph = Alg::GetCNodeFuncGraphPtr(cnode);
      auto callback = [&old_param_copyed_param_map, &sub_func_graph, this](AnfNodePtr &node) {
        if (!node->isa<ValueNode>()) node->set_func_graph(sub_func_graph);
        if (!node->isa<CNode>()) return;
        auto sub_cnode = node->cast<CNodePtr>();
        for (size_t i = 0; i < sub_cnode->inputs().size(); ++i) {
          auto input_node = sub_cnode->input(i);
          if (!input_node->isa<Parameter>()) continue;
          auto param = input_node->cast<ParameterPtr>();
          if (this->param_to_main_graph_node_mapping_.count(param) == 0) continue;
          auto it = old_param_copyed_param_map.find(param);
          if (it == old_param_copyed_param_map.end()) {
            auto copyed_param = this->ParameterClone(param, sub_func_graph);
            old_param_copyed_param_map.insert(std::make_pair(param, copyed_param));
            sub_cnode->set_input(i, copyed_param);
            continue;
          }
          sub_cnode->set_input(i, it->second);
        }
      };

      TraversalFuncGraph(sub_func_graph, callback);
      graph_manager->AddFuncGraph(sub_func_graph);
      sub_func_graph->DumpFuncGraph(std::to_string(my_index) + std::to_string(++test_index) + "_sub");
    }

    for (auto cnode : main_cnodes) {
      auto sub_func_graph = Alg::GetCNodeFuncGraphPtr(cnode);
      auto callback = [&cnode, &sub_func_graph, this](AnfNodePtr &node) {
        if (!node->isa<Parameter>()) return;
        auto param = node->cast<ParameterPtr>();
        auto it = this->param_to_main_graph_node_mapping_.find(param);
        if (it != this->param_to_main_graph_node_mapping_.end()) {
          cnode->add_input(it->second);
          sub_func_graph->add_parameter(param);
        }
      };

      TraversalFuncGraph(sub_func_graph, callback);
      sub_func_graph->set_flags("composite", true);
    }

    auto &last_main_cnode = main_cnodes.back();
    auto callback = [this, &last_main_cnode](AnfNodePtr &node) {
      if (!node->isa<CNode>()) return;
      auto cnode = node->cast<CNodePtr>();

      for (size_t i = 1; i < cnode->inputs().size(); ++i) {
        auto input_node = cnode->input(i);
        if (input_node == this->main_cnode_) cnode->set_input(i, last_main_cnode);
      }
    };

    TraversalFuncGraph(main_root_, callback);

    return main_root_;
  }

  static FuncGraphDecomposePtr MakeFuncGraphDecompose(const CNodePtr &main_cnode, PickFunc pick_func) {
    if (main_cnode == nullptr || main_cnode->func_graph() == nullptr) return nullptr;
    FuncGraphDecompose *func_graph_decompose_ptr = new (std::nothrow) FuncGraphDecompose(main_cnode, pick_func);
    if (!func_graph_decompose_ptr) {
      RSP_LOG << "GET A LOOP" << std::endl;
      return nullptr;
    }
    return std::shared_ptr<FuncGraphDecompose>(func_graph_decompose_ptr);
  }

 private:
  FuncGraphDecompose(const CNodePtr &main_cnode, PickFunc pick_func)
      : main_root_(main_cnode->func_graph()),
        main_cnode_(main_cnode),
        pick_func_(pick_func),
        param_to_main_graph_node_mapping_(){}

  void GenParamMap() {
    auto sub_func_graph = Alg::GetCNodeFuncGraphPtr(main_cnode_);
    MS_ASSERT(main_cnode->inputs().size() == sub_funcmain_cnode_ameters().size() + 1);
    const auto &param_arr = sub_func_graph->parameters();
    for (size_t i = 0; i < sub_func_graph->parameters().size(); ++i) {
      auto param = param_arr[i];
      MS_ASSERT(irpass::IsParam(param));
      param_to_main_graph_node_mapping_[param->cast<ParameterPtr>()] = main_cnode_->input(i + 1);
    }
  }
  ParameterPtr ParameterClone(const ParameterPtr &param, FuncGraphPtr func) {
    ParameterPtr param_c = std::make_shared<Parameter>(func);
    param_c->set_name(param->name());
    param_c->set_abstract(param->abstract());
    param_to_main_graph_node_mapping_[param_c] = param_to_main_graph_node_mapping_[param];
    return param_c;
  }

  void Grouping(std::vector<vector<AnfNodePtr>> *node_groups) {
    node_groups->clear();
    auto sub_func_graph = Alg::GetCNodeFuncGraphPtr(main_cnode_);
    CNPtrArray picked_cnode;
    RSP_LOG << "pick start" << std::endl;
    pick_func_(sub_func_graph, picked_cnode);
    RSP_LOG << "pic end" << std::endl;
    picked_cnode.push_back(sub_func_graph->get_return());

    std::unordered_set<AnfNodePtr> outof_nodes;
    for (auto &cnode : picked_cnode) {
      vector<AnfNodePtr> group;

      auto callback = [&group, &outof_nodes](AnfNodePtr &node) {
        if (!node->isa<CNode>()) return;
        if (outof_nodes.count(node)) return;
        outof_nodes.insert(node);
        group.push_back(node);
      };
      RSP_LOG << cnode->DebugString() << std::endl;
      TraversalFuncGraphFromCNode(cnode, callback);
      RSP_LOG << "this cnode travel end" << std::endl;
      std::unordered_map<AnfNodePtr, AnfNodePtr> old_valuenode_and_param_map;
      std::vector<AnfNodePtr> cp_nodes;
      for (auto sub_node : group) {
        auto sub_cnode = sub_node->cast<CNodePtr>();
        cp_nodes.push_back(sub_cnode->input(0));
        for (size_t i = 1; i < sub_cnode->inputs().size(); ++i) {
          auto in_node = sub_cnode->input(i);
          if (in_node->isa<CNode>()) continue;
          auto it = old_valuenode_and_param_map.find(in_node);
          if (it != old_valuenode_and_param_map.end()) {
            sub_cnode->set_input(i, it->second);
          } else {
            if (in_node->isa<Parameter>()) {
              auto param = in_node->cast<ParameterPtr>();
              auto cp_param = this->ParameterClone(param, std::make_shared<FuncGraph>());
              cp_nodes.push_back(cp_param);
              old_valuenode_and_param_map.insert(std::make_pair(param, cp_param));
              sub_cnode->set_input(i, cp_param);
            }
            if (in_node->isa<ValueNode>()) {
              auto value_node = in_node->cast<ValueNodePtr>();
              auto cp_value_node = NewValueNode(value_node->value());
              cp_nodes.push_back(cp_value_node);
              old_valuenode_and_param_map.insert(std::make_pair(value_node, cp_value_node));
              sub_cnode->set_input(i, cp_value_node);
            }
          }
        }
      }
      group.insert(group.end(), cp_nodes.begin(), cp_nodes.end());

      if (!group.empty()) node_groups->emplace_back(std::move(group));
    }
  }

  FuncGraphPtr main_root_;
  CNodePtr main_cnode_;
  PickFunc pick_func_;
  std::unordered_map<ParameterPtr, AnfNodePtr> param_to_main_graph_node_mapping_;
};

void PickReduceCNode(const FuncGraphPtr &root, CNPtrArray &reduce_cnodes) {
  auto match_reduce_node = [&reduce_cnodes](AnfNodePtr &node) {
    if (IsPrimitiveCNode(node, prim::kPrimReduceSum)) reduce_cnodes.push_back(node->cast<CNodePtr>());
  };

  TraversalFuncGraph(root, match_reduce_node);

  // If you can travel from A reduce node to B reduce node. B reduce node will
  // delete
  std::unordered_set<CNodePtr> cnode_filter;
  cnode_filter.insert(reduce_cnodes.begin(), reduce_cnodes.end());

  for (auto &cnode : reduce_cnodes) {
    auto filter_match = [&cnode_filter, &cnode](AnfNodePtr &node) {
      if (!node->isa<CNode>()) return;
      auto local_cnode = node->cast<CNodePtr>();
      if (local_cnode == cnode) return;
      auto it = cnode_filter.find(local_cnode);
      if (it != cnode_filter.end()) cnode_filter.erase(it);
    };

    TraversalFuncGraphFromCNode(cnode, filter_match);
  }
  reduce_cnodes.assign(cnode_filter.begin(), cnode_filter.end());
}

}  // namespace rsp

FuncGraphPtr ReduceSplit(const FuncGraphPtr &root) {
  root->DumpFuncGraph("./reduce_root");
  auto mnr = root->manager();
  rsp::CNPtrArray main_cnodes;
  auto callback = [&main_cnodes](AnfNodePtr &main_node) {
    if (!main_node->isa<CNode>()) return;
    auto main_cnode = main_node->cast<CNodePtr>();
    auto attr_input = main_cnode->input(kAnfPrimitiveIndex);
    if (!attr_input->isa<ValueNode>()) return;
    auto value_node = attr_input->cast<ValueNodePtr>();
    auto value = value_node->value();
    if (!value) return;
    if (!value->isa<FuncGraph>()) return;
    if (!value->cast<FuncGraphPtr>()->has_flag("composite")) return;
    main_cnodes.push_back(main_cnode);
  };

  rsp::TraversalFuncGraph(root, callback);
  rsp::RSP_LOG << "collect main_cnode" << std::endl;
  FuncGraphPtr main_root = root;

  for (auto main_cnode : main_cnodes) {
    auto gdcomp = rsp::FuncGraphDecompose::MakeFuncGraphDecompose(main_cnode, rsp::PickReduceCNode);
    if (gdcomp == nullptr) continue;
    main_root = gdcomp->Decompose();
  }
  mnr->RemoveRoots();
  mnr->KeepRoots({main_root});

  main_root->DumpFuncGraph("./reduce_after");
  return main_root;
}

}  // namespace opt
}  // namespace mindspore
