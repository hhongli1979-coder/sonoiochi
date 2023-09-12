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

#include <string>
#include <vector>
#include <memory>
#include "include/backend/distributed/mode/execution_mode.h"
#include "include/backend/distributed/graph/utils.h"
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ops/framework_ops.h"

namespace mindspore {
namespace distributed {
DistributedExecutionMode::DistributedExecutionMode(const FuncGraphPtr &fg, uint32_t rank_id, const std::string &role)
    : root_(fg), rank_id_(rank_id), ms_role_(role) {
  fgs_ = root_->manager()->func_graphs();
}

DistributedExecutionMode::~DistributedExecutionMode() {
  root_ = nullptr;
  fgs_ = {};
}

GraphPartitionLabels DistributedExecutionMode::Dye() {
  MS_EXCEPTION_IF_NULL(root_);
  if (!CheckGraphLabelValidation()) {
    MS_LOG(EXCEPTION) << "The labels of graph " << root_->ToString()
                      << " is invalid. It may have rank label and rank list label at the same time.";
  }

  default_label_ = LabelFactory::instance()->GenerateDefaultLabel(fgs_, use_rank_label_, use_rank_list_label_);
  MS_EXCEPTION_IF_NULL(default_label_);
  MS_LOG(INFO) << "Default label is " << default_label_->ToString();

  // After these two methods, all nodes/graphs must have corresponding labels.
  g_labels_ = DyeFuncGraphs();
  n_labels_ = DyeNodes();
  return {g_labels_, n_labels_};
}

InterProcessEdgePtrList DistributedExecutionMode::GenerateInterProcessEdges(const GraphPartitionLabels &dist_labels) {
  MS_EXCEPTION_IF_NULL(root_);
  InterProcessEdgePtrList edges;
  AnfNodePtrList all_nodes = DeepScopedGraphSearch(root_->get_return());
  for (const auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    // Only support to split CNodes to other processes to make sense.
    if (!node->isa<CNode>()) {
      continue;
    }
    auto node_inputs_edges = GenerateEdgesByNodeInputs(node->cast<CNodePtr>());
    (void)edges.insert(edges.end(), node_inputs_edges.cbegin(), node_inputs_edges.cend());
  }
  return edges;
}

bool DistributedExecutionMode::CheckGraphLabelValidation() {
  MS_EXCEPTION_IF_NULL(root_);
  bool has_rank_label = false;
  bool has_rank_list_label = false;
  for (const FuncGraphPtr &fg : fgs_) {
    MS_EXCEPTION_IF_NULL(fg);
    MS_LOG(DEBUG) << "Check label validation for graph " << fg->ToString();
    // Check whether func_graph's rank label or rank list label exist.
    // Can't cover has_rank_label and has_rank_list_label by assign them with (fg->get_attr(kOpLabelRankId) != nullptr).
    if (fg->get_attr(kOpLabelRankId) != nullptr) {
      has_rank_label = true;
    }
    if (fg->get_attr(kLabelRankList) != nullptr) {
      has_rank_list_label = true;
    }
    if (has_rank_label && has_rank_list_label) {
      MS_LOG(ERROR) << "Graph can't have both rank label and rank list label.";
      return false;
    }

    AnfNodePtrList all_nodes = DeepScopedGraphSearch(fg->get_return());
    for (const AnfNodePtr &node : all_nodes) {
      MS_EXCEPTION_IF_NULL(node);
      if (!node->isa<CNode>()) {
        continue;
      }
      CNodePtr cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      bool is_prim = IsValueNode<Primitive>(cnode->input(0));
      // Check node the same way as checking func_graph.
      // Don't cover has_rank_label and has_rank_list_label as well.
      if (is_prim ? common::AnfAlgo::HasNodeAttr(kOpLabelRankId, cnode) : cnode->HasAttr(kOpLabelRankId)) {
        has_rank_label = true;
      }
      if (is_prim ? common::AnfAlgo::HasNodeAttr(kLabelRankList, cnode) : cnode->HasAttr(kLabelRankList)) {
        has_rank_list_label = true;
      }
      if (has_rank_label && has_rank_list_label) {
        MS_LOG(ERROR) << "Graph can't have both rank label and rank list label.";
        return false;
      }
    }
  }
  MS_LOG(INFO) << "Root graph has rank label: " << has_rank_label << ", rank list label: " << has_rank_list_label;
  use_rank_label_ = has_rank_label;
  use_rank_list_label_ = has_rank_list_label;
  return true;
}

GraphLabels DistributedExecutionMode::DyeFuncGraphs() {
  GraphLabels g_labels;
  // The default label with root rank(rank 0);
  DistLabelPtr label_with_root_rank = nullptr;
  for (const FuncGraphPtr &fg : fgs_) {
    MS_EXCEPTION_IF_NULL(fg);
    DistLabelPtr label = LabelFactory::instance()->ParseDistLabel(fg, use_rank_label_, use_rank_list_label_);
    if (label != nullptr) {
      g_labels[fg] = label;
      MS_LOG(INFO) << "FuncGraph " << fg->ToString() << " has distributed label: " << label->ToString();
    } else {
      MS_LOG(DEBUG) << "FuncGraph " << fg->ToString()
                    << " has not distributed label set by user, so set it with default label: "
                    << default_label_->ToString();
      g_labels[fg] = default_label_;
    }
  }
  return g_labels;
}

NodeLabels DistributedExecutionMode::DyeNodes() {
  NodeLabels n_labels;
  for (const FuncGraphPtr &fg : fgs_) {
    MS_EXCEPTION_IF_NULL(fg);
    AnfNodePtrList all_nodes = FuncGraph::TopoSort(fg->get_return());
    for (const AnfNodePtr &node : all_nodes) {
      MS_EXCEPTION_IF_NULL(node);

      // Set label for non-cnode nodes.
      if (!node->isa<CNode>()) {
        n_labels[node] = default_label_;
        continue;
      }

      // Set label for call nodes.
      if (common::AnfAlgo::IsCallNode(node)) {
        // If this is a call node, inherit distributed label from the func_graph it's calling.
        FuncGraphPtr call_func_graph = GetCallNodeFuncGraph(node->cast<CNodePtr>());
        if (call_func_graph != nullptr) {
          n_labels[node] = g_labels_[call_func_graph];
        } else {
          // Sometimes call node's first input is not a func_graph, so we just set default label.
          n_labels[node] = default_label_;
        }
        continue;
      }

      // Set label for ordinary cnodes.
      DistLabelPtr label = LabelFactory::instance()->ParseDistLabel(node, use_rank_label_, use_rank_list_label_);
      if (label != nullptr) {
        n_labels[node] = label;
        MS_LOG(INFO) << "Node " << node->DebugString() << " has user-setting distributed label: " << label->ToString();
      } else {
        FuncGraphPtr node_fg = node->func_graph();
        MS_EXCEPTION_IF_NULL(node_fg);
        // If node has no user-setting label, inherit label from its func_graph instead of default label. Because graph
        // may have user-setting label.
        if (g_labels_.count(node_fg) == 0) {
          MS_LOG(EXCEPTION) << "Node [" << node->DebugString() << "]'s func_graph " << node_fg->ToString()
                            << " has no label.";
        }
        n_labels[node] = g_labels_[node_fg];
        MS_LOG(DEBUG) << "Node " << node->DebugString() << " has distributed label: " << n_labels[node]->ToString();
      }
    }
  }
  return n_labels;
}

InterProcessEdgePtrList DistributedExecutionMode::GenerateEdgesByNodeInputs(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  InterProcessEdgePtrList node_input_edges;
  for (size_t i = kIndex1; i < cnode->inputs().size(); i++) {
    const AnfNodePtr &input_i = cnode->inputs()[i];
    MS_EXCEPTION_IF_NULL(input_i);

    if (NeedSkipInput(cnode, input_i)) {
      MS_LOG(DEBUG) << "Skip input " << input_i->DebugString() << " of cnode " << cnode->DebugString();
      continue;
    }

    SrcNodeInfo src = {input_i, kIndex0, n_labels_[input_i]};
    DstNodeInfo dst = {cnode, i, n_labels_[cnode]};
    InterProcessEdgePtr this_input_edge = CommEdgeFactory::instance()->CreateEdge(src, dst);
    if (this_input_edge == nullptr) {
      MS_LOG(EXCEPTION) << "Fail to create inter-process edge for src: " << input_i->DebugString()
                        << " to dst: " << cnode->DebugString() << ", input index: " << i - kSizeOne;
    }
    node_input_edges.emplace_back(this_input_edge);
  }
  return node_input_edges;
}

bool DistributedExecutionMode::NeedSkipInput(const CNodePtr &cnode, const AnfNodePtr &input) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(input);

  if (n_labels_.count(cnode) == kSizeZero || n_labels_.count(input) == kSizeZero) {
    MS_LOG(EXCEPTION) << cnode->fullname_with_scope() << " or " << input->fullname_with_scope()
                      << " does not have corresponding distributed label.";
  }
  bool same_label = n_labels_[cnode]->WeakEqual(n_labels_[input]);
  bool is_cnode = input->isa<CNode>();
  bool input_is_load = IsPrimitiveCNode(input, prim::kPrimLoad);

  // If this input is not a cnode, or its label is not the same as this cnode, or the input is 'Load' node, skip this
  // input.
  return !is_cnode || same_label || input_is_load;
}
}  // namespace distributed
}  // namespace mindspore
