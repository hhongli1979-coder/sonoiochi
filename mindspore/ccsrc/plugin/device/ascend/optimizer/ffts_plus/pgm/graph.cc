// /**
//  * Copyright 2022 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  *

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/graph.h"

#include <utility>
#include <string>
#include <unordered_map>
#include <vector>
#include <set>

#include "abstract/dshape.h"
#include "kernel/common_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"

#include "plugin/device/ascend/optimizer/ffts_plus/pgm/core.h"

namespace mindspore::opt::pgm {

template <bool IsInput>
std::vector<Tensor> CollectTensors(const CNodePtr &node) {
  const size_t num_tensors =
    IsInput ? common::AnfAlgo::GetInputTensorNum(node) : common::AnfAlgo::GetOutputTensorNum(node);
  MS_LOG(DEBUG) << "Number of tensors: " << num_tensors;
  std::vector<Tensor> tensors(num_tensors);

  for (size_t input_idx = 0; input_idx < num_tensors; ++input_idx) {
    auto dtype = IsInput ? common::AnfAlgo::GetPrevNodeOutputInferDataType(node, input_idx)
                         : common::AnfAlgo::GetOutputInferDataType(node, input_idx);
    MS_LOG(DEBUG) << "The dtype name is: " << TypeIdToString(dtype);
    size_t dtype_size = 0;
    if (dtype != 7) {
      // UnitSizeInBytes throws an exception with KMetaNoneType
      dtype_size = kernel::UnitSizeInBytes(dtype);
    }
    MS_LOG(DEBUG) << "Tensor idx: " << input_idx << " dtype: " << dtype_size;
    std::vector<size_t> shape = IsInput ? common::AnfAlgo::GetPrevNodeOutputInferShape(node, input_idx)
                                        : common::AnfAlgo::GetOutputInferShape(node, input_idx);
    MS_LOG(DEBUG) << "shape len: " << shape;
    tensors.push_back(Tensor{input_idx, dtype, std::move(shape), dtype_size});
  }

  return tensors;
}

PreOptNode::PreOptNode(PreOptNodeId id, CoreTypeInfo core_type_info, std::string name,
                       const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs,
                       std::vector<std::shared_ptr<PreOptNode>> parents,
                       std::vector<std::weak_ptr<PreOptNode>> children, const CutPlan &cut_plan)
    : id_(id),
      name_(std::move(name)),
      core_type_info_(core_type_info),
      inputs_(inputs),
      outputs_(outputs),
      parents_(std::move(parents)),
      children_(std::move(children)),
      cut_plan_(cut_plan) {}

void PreOptNode::AddChild(std::weak_ptr<PreOptNode> &&child) { this->children_.push_back(child); }

const std::vector<Tensor> &PreOptNode::GetOutputs() const { return this->outputs_; }

const std::vector<Tensor> &PreOptNode::GetInputs() const { return this->inputs_; }

const std::vector<std::shared_ptr<PreOptNode>> &PreOptNode::GetParents() const { return this->parents_; }

const std::vector<std::weak_ptr<PreOptNode>> &PreOptNode::GetChildren() const { return this->children_; }

const Thread &PreOptGraph::GetThread(ThreadId thread_id) const {
  const auto idx = this->threads_ids_.at(thread_id);
  return this->threads_.value()[idx];
}

const Thread &PreOptGraph::GetThread(uint32_t thread_idx) const { return this->threads_.value()[thread_idx]; }

const PreOptNode &PreOptGraph::GetNode(PreOptNodeId pre_opt_node_id) const {
  const auto idx = this->nodes_ids_.at(pre_opt_node_id);
  return *pre_opt_nodes_[idx];
}

PreOptGraph::PreOptGraph(const InputGraph &input_graph) {
  MS_LOG(DEBUG) << "Creating the POG";

  std::unordered_map<AnfNodePtr, size_t> anfptr2index;  // map to index, serves also as seen set
  std::vector<std::shared_ptr<PreOptNode>> pons;
  std::vector<std::vector<std::weak_ptr<PreOptNode>>> children;  // vector containing the children of each node.

  const auto nodes = TopoSort(input_graph.get_return());

  // Init the array
  for (auto node : nodes) {
    if (AnfUtils::IsRealCNodeKernel(node)) {
      MS_ASSERT(anfptr2index.count(node) == 0);
      pons.push_back(std::make_shared<PreOptNode>());
      children.push_back({});
      anfptr2index.insert(make_pair(std::move(node), pons.size() - 1));
    }
  }
  for (const auto &node : nodes) {
    if (AnfUtils::IsRealCNodeKernel(node)) {
      const auto cnode = node->cast<CNodePtr>();
      MS_LOG(DEBUG) << "Collecting the tensors of CNode: " << cnode->fullname_with_scope() << "...";
      // Obtaining the tensors
      MS_LOG(DEBUG) << "Collecting inputs ...";
      const auto ipt_tensors = CollectTensors<true>(cnode);
      MS_LOG(DEBUG) << "Collecting outputs ...";
      const auto out_tensors = CollectTensors<false>(cnode);
      const auto core_type_name = AnfAlgo::GetCoreType(cnode);

      // Creating the PreOptNode
      const auto pon_idx = anfptr2index[cnode];
      const auto &new_pre_opt_node = pons[pon_idx];
      std::vector<std::shared_ptr<PreOptNode>> parents;
      // For each parent node we are going to update the edges. the parent gets created also if they were present.
      // We add the parent to the parents list, and we update the children of the parents. Even if the parent wasn't
      // visited yes we will rewrite it saving the children.
      MS_LOG(DEBUG) << "Add parents to the PON";
      for (const auto &ipt : cnode->inputs()) {
        if (AnfUtils::IsRealCNodeKernel(ipt)) {
          if (anfptr2index.count(ipt) == 1) {
            const auto parent_idx = anfptr2index[ipt];
            auto &children_of_parent = children[parent_idx];
            children_of_parent.push_back(new_pre_opt_node);
            parents.push_back(pons[parent_idx]);
            MS_LOG(DEBUG) << "Parent: " << ipt->fullname_with_scope() << " Added.";
          } else {
            MS_LOG(DEBUG) << "This parent is not in the subgraph: " << ipt->fullname_with_scope();
          }
        }
      }

      const auto pon_name = cnode->fullname_with_scope();
      // init the new PON. The children must be the old ones because they were maintained even before the creation
      // TODO(samuelbt) implement core_type, slice_info
      *new_pre_opt_node = PreOptNode(pon_idx, {StringToCoreType(core_type_name), core_type_name}, pon_name, ipt_tensors,
                                     out_tensors, parents, {}, CutPlan());
      MS_LOG(DEBUG) << "Created PON: " << pon_name;
    }
  }
  MS_LOG(DEBUG) << "Populating the children for node in the pre opt graph.";
  for (size_t node_idx = 0; node_idx < pons.size(); ++node_idx) {
    for (auto child : children[node_idx]) {
      pons[node_idx]->AddChild(std::move(child));
    }
    MS_LOG(DEBUG) << "Node :" << pons[node_idx]->GetName() << " with " << children[node_idx].size()
                  << " children Done.";
  }

  this->id_ = input_graph.graph_id();  // RootKernelGraph ?
  this->pre_opt_nodes_ = std::move(pons);

  this->nodes_ids_ = {};
  for (size_t idx = 0; idx < this->pre_opt_nodes_.size(); ++idx) {
    this->nodes_ids_[this->pre_opt_nodes_[idx]->GetId()] = idx;
  }
  // BreadFirstSearch(this->pre_opt_nodes_[0]);
}

}  // namespace mindspore::opt::pgm
