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

#ifndef MINDSPORE_CCSRC_PARALLEL_ALLREDUCE_FUSION_ALLREDUCE_NODE_H_
#define MINDSPORE_CCSRC_PARALLEL_ALLREDUCE_FUSION_ALLREDUCE_NODE_H_

#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "ir/anf.h"
#include "parallel/status.h"

namespace mindspore {
namespace parallel {
class AllreduceNode;
using AllreduceNodePtr = std::shared_ptr<AllreduceNode>;

class AllreduceNode {
 public:
  AllreduceNode()
      : cnode_ptr_(nullptr),
        prev_(),
        next_(),
        paras_(),
        para_size_map_(),
        curr_para_size_(0),
        depend_comp_cost_(0),
        curr_comp_cost_(0),
        comp_cost_(0) {}
  Status Init(const CNodePtr& cnode_ptr);
  Status AddPara(const AnfNodePtr& node_ptr);
  Status RemovePara(const AnfNodePtr& node_ptr);
  const std::unordered_set<AnfNodePtr>& paras() const { return paras_; }
  double curr_para_size() const { return curr_para_size_; }
  virtual ~AllreduceNode() = default;
  // Add previous node
  // prev_node is the previous to be added
  // max is the current max depend_comp_cost of the AllreduceGraph
  Status AddPrev(const AllreduceNodePtr& prev_node, double dist, double* max);
  Status AddNext(const AllreduceNodePtr& next_node);
  double depend_comp_cost() const { return depend_comp_cost_; }
  double curr_comp_cost() const { return curr_comp_cost_; }
  double comp_cost() const { return comp_cost_; }
  void set_comp_cost(double comp_cost) { comp_cost_ = comp_cost; }
  void AddDependFeatSize(double add_dist) { depend_comp_cost_ += add_dist; }
  const std::vector<AllreduceNodePtr>& next() const { return next_; }
  void ToString() const;
  bool operator<(const AllreduceNode& node) const { return depend_comp_cost_ < node.depend_comp_cost(); }
  bool operator>(const AllreduceNode& node) const { return depend_comp_cost_ > node.depend_comp_cost(); }

 private:
  CNodePtr cnode_ptr_;
  std::vector<AllreduceNodePtr> prev_;
  std::vector<AllreduceNodePtr> next_;
  std::unordered_set<AnfNodePtr> paras_;
  std::unordered_map<AnfNodePtr, double> para_size_map_;
  double curr_para_size_;
  // The backward computation cost this node depend, including this node.
  double depend_comp_cost_;
  // The backward computation cost of this node.
  double curr_comp_cost_;
  // The backward computation cost from the first backward operator to this node.
  // comp_cost_ is different from depend_comp_cost_ if nodes can be executed in paralllel.
  // comp_cost_ is the computation time from backward begin to the time this node is executed;
  // depend_comp_cost_ is the least depend computation time from backward begin to this node.
  // comp_cost_ may be greater than depend_comp_cost_.
  double comp_cost_;
};
}  // namespace parallel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PARALLEL_ALLREDUCE_FUSION_ALLREDUCE_NODE_H_
