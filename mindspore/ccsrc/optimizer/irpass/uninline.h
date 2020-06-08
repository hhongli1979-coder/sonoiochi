/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_OPTIMIZER_IRPASS_UNINLINE_H_
#define MINDSPORE_CCSRC_OPTIMIZER_IRPASS_UNINLINE_H_

#include <deque>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include "glog/logging.h"
#include "ir/anf.h"
#include "ir/base.h"
#include "ir/manager.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "optimizer/irpass.h"
#include "optimizer/irpass/inline.h"
#include "optimizer/opt.h"
#include "optimizer/optimizer.h"
#include "ir/visitor.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "operator/ops.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace opt {
namespace irpass {

static std::string genParameterName() {
  static int i = 0;
  return std::string("ulr_add_prm_") + std::to_string(i++);
}

class UnlinerNodeFinder {
 public:
  UnlinerNodeFinder() = default;
  void operator()(const FuncGraphPtr &fg, AnfNodePtrList &find_cnode) {
    for (auto &node : fg->nodes()) {
      if (!IsCNode(node)) continue;
      auto cnode = node->cast<CNodePtr>();
      auto &inputs = cnode->inputs();
      if (inputs.size() < 1 || !IsValueNode<Primitive>(inputs[0])) {
        continue;
      }
      auto value = GetValueNode<PrimitivePtr>(inputs[0]);
      if (value->name() == "ReduceSum") find_cnode.push_back(cnode);
    }
    std::deque<CNodePtr> deq;
    std::set<CNodePtr> s;
    for (auto node : find_cnode) {
      auto cnode = node->cast<CNodePtr>();
      deq.push_back(cnode);
      s.insert(cnode);
    }

    while (!deq.empty()) {
      auto &ft_node = deq.front();
      for (auto input : ft_node->inputs()) {
        if (input->isa<CNode>()) {
          auto input_cnode = input->cast<CNodePtr>();
          auto it = s.find(input_cnode);
          if (it != s.end()) s.erase(it);
          deq.push_back(input_cnode);
        }
      }
      deq.pop_front();
    }
    find_cnode.clear();
    for (auto node : s) {
      find_cnode.push_back(node);
    }
  }
};

class CreateFuncGraphFromCNode {
 public:
  CreateFuncGraphFromCNode() = default;
  FuncGraphPtr operator()(CNodePtr &cnode, FuncGraphManagerPtr mng) {
    FuncGraphPtr fg = std::make_shared<FuncGraph>();
    mng->AddFuncGraph(fg);
    fg->set_output(cnode);
    std::deque<CNodePtr> deq;
    deq.push_back(cnode);
    cnode->set_func_graph(fg);
    std::vector<AnfNodePtr> parameters;
    while (!deq.empty()) {
      auto &top = deq.front();
      for (auto i : top->inputs()) {
        i->set_func_graph(fg);
        if (i->isa<Parameter>()) parameters.push_back(i);
        if (i->isa<CNode>()) {
          deq.push_back(i->cast<CNodePtr>());
        }
      }
      deq.pop_front();
    }

    for (auto &node : fg->nodes()) node->set_func_graph(fg);
    mng->SetParameters(fg, parameters);
    fg->DumpFuncGraph("./sub");
    return fg;
  }
};

class AnalysisParamter {
 public:
  enum Mark { COPY = 0x11, KEEP = 0x01, MOVE = 0x10, NONE = 0x00 };

  AnalysisParamter() = default;
  void operator()(const FuncGraphPtr &fg, const AnfNodePtrList &find_cnode, const std::vector<AnfNodePtr> &ref_inputs) {
    auto &params = fg->parameters();
    CHECK_EQ(params.size() + 1, ref_inputs.size());
    for (size_t i = 1; i < ref_inputs.size(); ++i) {
      auto p = params[i - 1]->cast<ParameterPtr>();
      p->set_name(genParameterName());
      params_dic.insert(std::make_pair(p->name(), ref_inputs[i]));
    }
    for (auto x : find_cnode) fliter.insert(x->cast<CNodePtr>());
    doMark(fg->get_return(), true, KEEP);
    for (auto x : find_cnode) {
      auto cnode = x->cast<CNodePtr>();
      doMark(cnode, false, MOVE);
    }
  }

  AnfNodePtr Search(std::string param_name) {
    auto it = params_dic.find(param_name);
    CHECK(it != params_dic.end());
    return it->second;
  }

  Mark Status(std::string param_name) {
    auto it = status.find(param_name);
    if (it == status.end()) return NONE;
    return Mark(it->second);
  }

 private:
  void doMark(const CNodePtr &cnode, bool use_filter, Mark mark) {
    std::deque<CNodePtr> deq;
    deq.push_back(cnode);
    while (!deq.empty()) {
      auto &top = deq.front();
      for (auto i : top->inputs()) {
        if (i->isa<ValueNode>()) continue;
        if (i->isa<Parameter>()) {
          auto it = status.find(i->cast<ParameterPtr>()->name());
          if (it == status.end())
            status[i->cast<ParameterPtr>()->name()] = mark;
          else
            it->second &= mark;
        }
        if (i->isa<CNode>()) {
          if ((use_filter && fliter.count(cnode) == 0) || !use_filter) {
            deq.push_back(i->cast<CNodePtr>());
          }
        }
        deq.pop_front();
      }
    }
  }
  std::set<CNodePtr> fliter;
  std::map<std::string, int> status;
  std::map<std::string, AnfNodePtr> params_dic;
};

static std::string testStageName() {
  static int j = 0;
  return std::string("ulr_") + std::to_string(j++);
}


void checkproblem(FuncGraphPtr fg){
    
    for(auto &&x: fg->parameters())
    {
        std::cout<<x.get()<<std::endl;
    }

    std::deque<AnfNodePtr> deq;
    deq.push_back(fg->get_return());
    while(!deq.empty()){
        auto &ft = deq.front();
        if(ft->isa<Parameter>())
        {
            std::cout<<ft.get()<<std::endl;
        }
        if(ft->isa<CNode>())
        {
            auto c = ft->cast<CNodePtr>();
            for(auto x: c->inputs())
            {
                deq.push_back(x);
            }
        }
        deq.pop_front();
    }
    
}

class Uninliner : public AnfVisitor {
 public:
  Uninliner() = default;
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    auto &inputs = node->cast<CNodePtr>()->inputs();
    if (inputs.size() < 1 || !IsValueNode<FuncGraph>(inputs[0])) {
      return nullptr;
    }
    auto fg = GetValueNode<FuncGraphPtr>(inputs[0]);
    if (fg->get_bool_flag(FUNC_GRAPH_FLAG_DEFER_INLINE)) return nullptr;

    AnfNodePtrList find_cnode;
    // find root Cnode need to uninline
    UnlinerNodeFinder()(fg, find_cnode);
    // analysis original func parameter
    AnalysisParamter alsp;
    alsp(fg, find_cnode, inputs);

    std::map<std::string, AnfNodePtr> p_m_node;
    for (auto node_ : find_cnode) {
      ParameterPtr new_paramter = std::make_shared<Parameter>(fg);
      new_paramter->set_name(genParameterName());
      fg->manager()->Replace(node_, new_paramter);
      fg->add_parameter(new_paramter);
      p_m_node[new_paramter->name()] = node_;
    }

    std::vector<AnfNodePtr> fixed_params;
    for (auto s_p : fg->parameters()) {
      AnalysisParamter::Mark mark = alsp.Status(s_p->cast<ParameterPtr>()->name());
      switch (mark) {
        case AnalysisParamter::NONE:
          fixed_params.push_back(s_p);
          break;
        case AnalysisParamter::KEEP:
          fixed_params.push_back(s_p);
          break;
        case AnalysisParamter::MOVE:
          break;
        case AnalysisParamter::COPY:
          auto clone_param = std::make_shared<Parameter>(fg);
          clone_param->set_abstract(s_p->abstract());
          clone_param->set_name(s_p->cast<ParameterPtr>()->name());
          fixed_params.push_back(clone_param);
          break;
      };
    }
    fg->manager()->SetParameters(fg, fixed_params);

    auto mfg = node->func_graph();
    std::map<AnfNodePtr, AnfNodePtr> n_m_node;
    for (auto node_ : find_cnode) {
      auto cnode = node_->cast<CNodePtr>();
      auto sfg = CreateFuncGraphFromCNode()(cnode, mfg->manager());
      auto new_cnode = mfg->NewCNode();
      new_cnode->add_input(NewValueNode(sfg));
      for (auto s_p : sfg->parameters()) new_cnode->add_input(alsp.Search(s_p->cast<ParameterPtr>()->name()));
      n_m_node[node_] = new_cnode;
    }
    for (auto &x : p_m_node) {
      x.second = n_m_node[x.second];
    }

    auto alter_node = mfg->NewCNode();
    for (auto s_p : mfg->parameters()) {
      auto it = p_m_node.find(s_p->cast<ParameterPtr>()->name());
      if (it != p_m_node.end()) {
        alter_node->add_input(it->second);
        continue;
      }
      alter_node->add_input(alsp.Search(s_p->cast<ParameterPtr>()->name()));
    }
    mfg->DumpFuncGraph(testStageName() + "_uninline");

    return alter_node;
  }

 private:
  bool is_checked_{false}, is_recursive_{false};
  static const std::vector<std::pair<CriterionFuncType, bool>> criterions_;
};
bool UnlinerCheck(FuncGraphPtr, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node->func_graph());
  return true;
}
const std::vector<std::pair<CriterionFuncType, bool>> Uninliner::criterions_{{UnlinerCheck, true}};

}  // namespace irpass
}  // namespace opt
}  // namespace mindspore

#endif /* UNINLINE_H */
