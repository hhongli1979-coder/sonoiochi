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

#include "frontend/parallel/graph_util/graph_splitter.h"
#include <unordered_map>
#include <set>
#include <vector>
#include <string>
#include <utility>
#include <algorithm>
#include <memory>
#include "base/core_ops.h"
#include "mindspore/core/utils/ms_context.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/debug/draw.h"

namespace mindspore {
namespace parallel {
bool OperatorLabel::operator<(const OperatorLabel &label) const { return to_string() < label.to_string(); }

bool OperatorLabel::operator==(const OperatorLabel &label) const { return to_string() == label.to_string(); }

bool OperatorLabel::operator!=(const OperatorLabel &label) const { return to_string() != label.to_string(); }

bool OperatorLabel::LazyEqual(const OperatorLabel &label) const {
  auto mode = distributed::DistributedExecutionMode::kPSMode;
  if (kLabelMatchingFuncMap.count(mode) == 0) {
    MS_LOG(ERROR) << "The mode " << mode << " is invalid.";
    return false;
  }
  return kLabelMatchingFuncMap.at(mode)(label, *this);
}

std::string OperatorLabel::to_string() const { return std::to_string(rank_id) + "_" + ms_role; }

GraphSplitter::GraphSplitter(const FuncGraphPtr &func_graph, uint32_t rank_id, const std::string &role)
    : func_graph_(func_graph),
      rank_id_(rank_id),
      role_(role),
      mode_(distributed::DistributedExecutionMode::kPSMode),
      this_process_label_({rank_id, role}) {
  // default_label_ means the nodes should be on the process with default_label_. For example, all forward feed kernels
  // should be on all the Workers in PS mode.
  default_label_ = {0, distributed::kEnvRoleOfWorker};
  kPreSplitOptimizeGraphFuncMap[distributed::DistributedExecutionMode::kPSMode] =
    std::bind(&GraphSplitter::PreSplitOptimizeGraphForPS, this);
  kPostSplitOptimizeGraphFuncMap[distributed::DistributedExecutionMode::kPSMode] =
    std::bind(&GraphSplitter::PostSplitOptimizeGraphForPS, this, std::placeholders::_1);
}

GraphSplitter::~GraphSplitter() { node_labels_.clear(); }

void GraphSplitter::Run() {
  MS_EXCEPTION_IF_NULL(func_graph_);
  MS_EXCEPTION_IF_NULL(func_graph_->manager());

  // Step 1: Dye all the nodes of the whole func_graph_.
  DyeGraph();

  // Step 2: Pre splitting graph optimizer for this mode.
  kPreSplitOptimizeGraphFuncMap[mode_]();

  // Step 3: Generate the node segments with different labels.
  std::vector<SplitGraphSegment> segments = GenerateSplitSegments();
  // If the segment number is 0, there will be no distributed execution.
  if (segments.empty()) {
    return;
  }

  // Step 4: Create inter-process operators for segments with different labels.
  InterProcessOpEdgesInfo comm_edges = GenerateInterProcessOperators();

  // Step 5: Split the graph and eliminate extra nodes.
  SplitGraph(segments, comm_edges);

  // Step 6: Post splitting graph optimizer for this mode.
  kPostSplitOptimizeGraphFuncMap[mode_](comm_edges);
}

void GraphSplitter::DyeGraph() {
  MS_EXCEPTION_IF_NULL(func_graph_);

  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(func_graph_->get_return());
  (void)std::for_each(all_nodes.begin(), all_nodes.end(), [this](const AnfNodePtr &node) {
    MS_EXCEPTION_IF_NULL(node);
    // Mark all nodes with original label at the beginning. This means the node is supposed to be on the process with
    // default_label_.
    node_labels_[node] = default_label_;
    if (node->isa<CNode>()) {
      // For CNodes, mark them with the label passed by frontend if has one.
      CNodePtr cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      OperatorLabel label = GetSplitLabel(cnode);
      node_labels_[node] = label;
    }

    // If the node's label is the same as this process's, set its label to this_process_label_.
    if (this_process_label_.LazyEqual(node_labels_[node])) {
      node_labels_[node] = this_process_label_;
    }
  });
}

void GraphSplitter::PreSplitOptimizeGraphForPS() { ProcessForSplittedOptimizer(); }

void GraphSplitter::PostSplitOptimizeGraphForPS(const InterProcessOpEdgesInfo &comm_edges) {
  // Judge the node role number validation.
  uint32_t worker_num = ClusterContext::instance()->node_num(distributed::kEnvRoleOfWorker);
  if (worker_num == 0) {
    MS_LOG(EXCEPTION) << "In PS mode, worker number should be greater than 0.";
  }
  uint32_t server_num = ClusterContext::instance()->node_num(distributed::kEnvRoleOfServer);
  if (server_num == 0) {
    MS_LOG(EXCEPTION) << "In PS mode, server number should be greater than 0.";
  }
  // Only multiple worker scenario needs this optimizer.
  if (worker_num < kNeedGradAccumWorkerNum) {
    return;
  }

  MS_EXCEPTION_IF_NULL(func_graph_);
  auto return_node = func_graph_->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> nodes = FuncGraph::TopoSort(return_node);
  std::vector<CNodePtr> ps_optimizer_node_list = FilterPSOptimizerList(nodes);

  // Duplicate out degrees for ps optimizers because defaultly there's only one edge to the rank 0 worker.
  for (const auto &ps_optimizer : ps_optimizer_node_list) {
    for (const auto &edge_info : comm_edges) {
      if (edge_info.first.src_node == ps_optimizer) {
        // The optimizer's output should always connect to Send node which is the input of a MakeTuple node.
        // We need to replace the MakeTuple node with a new one.
        const auto &origin_send_node = std::get<0>(edge_info.second);
        std::vector<AnfNodePtr> new_make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), origin_send_node};
        AnfNodePtr dst_node = edge_info.first.dst_node;
        for (uint32_t i = 1; i < worker_num; i++) {
          OperatorLabel worker_label = {i, distributed::kEnvRoleOfWorker};
          InterProcessOpEdge edge = {ps_optimizer, node_labels_[ps_optimizer], dst_node, worker_label};
          auto duplicated_send_node = GenerateSendNode(edge);
          new_make_tuple_inputs.emplace_back(duplicated_send_node);
        }
        auto new_make_tuple_node = func_graph_->NewCNode(new_make_tuple_inputs);
        new_make_tuple_node->set_abstract(new_make_tuple_inputs.back()->abstract());
        (void)func_graph_->manager()->Replace(origin_send_node, new_make_tuple_node);
      }
    }
  }
}

std::vector<SplitGraphSegment> GraphSplitter::GenerateSplitSegments() {
  MS_EXCEPTION_IF_NULL(func_graph_);
  auto return_node = func_graph_->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> nodes = FuncGraph::TopoSort(return_node);

  std::vector<SplitGraphSegment> results = {};
  SplitGraphSegment segment;
  OperatorLabel last_label = this_process_label_;
  segment.label = last_label;
  for (auto &n : nodes) {
    if (!n->isa<CNode>()) {
      continue;
    }
    auto cnode_split_label = node_labels_[n];
    // If this node's label is not the same as last node's, create a segment from 'segment_nodes'.
    if (cnode_split_label != last_label && !segment.nodes.empty()) {
      (void)results.emplace_back(segment);
      segment.nodes.clear();
    }
    // Mark the last label.
    last_label = cnode_split_label;
    segment.label = cnode_split_label;
    (void)segment.nodes.emplace_back(n);
  }

  // Add the last segment.
  (void)results.emplace_back(segment);
  MS_LOG(INFO) << "Segments number with different distributed split labels is " << results.size();
  return results;
}

InterProcessOpEdgesInfo GraphSplitter::GenerateInterProcessOperators() {
  InterProcessOpEdgesInfo comm_edges = {};
  MS_EXCEPTION_IF_NULL(func_graph_);
  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(func_graph_->get_return());
  for (auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    // Only support to split CNode to other process.
    if (!node->isa<CNode>()) {
      continue;
    }

    // Generating send/recv nodes for each nodes' inputs will be enough.
    auto node_inputs_comm_edges = GenerateInterProcessOpsForNodeInputs(node);
    comm_edges.insert(node_inputs_comm_edges.begin(), node_inputs_comm_edges.end());
  }
  MS_LOG(INFO) << "The communication edge number is " << comm_edges.size();
  return comm_edges;
}

void GraphSplitter::SplitGraph(const std::vector<SplitGraphSegment> &segments,
                               const InterProcessOpEdgesInfo &comm_edges) {
  // The list of corresponding in and out degrees. In another word, the map between one segments' input send nodes. and
  // output recv nodes.
  std::vector<std::pair<std::vector<AnfNodePtr>, std::vector<AnfNodePtr>>> in_out_degree_list;

  // Traverse all the segments to add Depend for this process's graph.
  for (const auto &segment : segments) {
    // If this segment should be on current process, continue.
    if (segment.label == this_process_label_) {
      continue;
    }
    std::vector<AnfNodePtr> nodes = segment.nodes;
    if (nodes.empty()) {
      MS_LOG(EXCEPTION) << "This segment is empty.";
      return;
    }

    auto segment_first_node = nodes[0];
    if (node_labels_[segment_first_node] != segment.label) {
      MS_LOG(EXCEPTION) << "Node label " << node_labels_[segment_first_node].to_string()
                        << " is not the same as segment label " << segment.label.to_string();
    }

    // Prepare for adding Depend between in-degree and out-degree of this segment because the execution order should be
    // kept consistent.
    std::vector<AnfNodePtr> concerned_in_degree_nodes = FindInterProcessInDegree(nodes, comm_edges);
    std::vector<AnfNodePtr> concerned_out_degree_nodes = FindInterProcessOutDegree(nodes, comm_edges);
    if (concerned_in_degree_nodes.empty()) {
      continue;
    }
    in_out_degree_list.emplace_back(std::make_pair(concerned_in_degree_nodes, concerned_out_degree_nodes));
  }

  if (in_out_degree_list.empty()) {
    auto return_value_node = GenerateMockValueNode(false);
    (void)func_graph_->manager()->Replace(func_graph_->output(), return_value_node);
  }

  // This tuple is key to the dependency of send nodes so that they will not be optimized out in some cases.
  std::vector<AnfNodePtr> send_node_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
  for (size_t i = 0; i < in_out_degree_list.size(); i++) {
    auto &concerned_in_degree_nodes = in_out_degree_list[i].first;
    auto &concerned_out_degree_nodes = in_out_degree_list[i].second;
    send_node_tuple_inputs.insert(send_node_tuple_inputs.end(), concerned_in_degree_nodes.begin(),
                                  concerned_in_degree_nodes.end());
    if (concerned_out_degree_nodes.empty()) {
      // If this is the last segment's in and out degrees and has no out degrees, connect the send nodes to graph's
      // output.
      if (i == in_out_degree_list.size() - 1) {
        auto make_tuple_node = func_graph_->NewCNode(send_node_tuple_inputs);
        std::vector<AnfNodePtr> out = {NewValueNode(prim::kPrimDepend)};
        out.push_back(send_node_tuple_inputs.back());
        out.push_back(make_tuple_node);
        auto out_node = func_graph_->NewCNode(out);
        MS_EXCEPTION_IF_NULL(out_node);
        out_node->set_abstract(send_node_tuple_inputs.back()->abstract());
        (void)func_graph_->manager()->Replace(func_graph_->output(), out_node);
      }
    } else {
      auto make_tuple_node = func_graph_->NewCNode(send_node_tuple_inputs);
      for (auto &recv : concerned_out_degree_nodes) {
        std::vector<AnfNodePtr> depend_input = {NewValueNode(prim::kPrimDepend), recv->cast<CNodePtr>()->inputs()[1],
                                                make_tuple_node};
        auto depend = func_graph_->NewCNode(depend_input);
        depend->set_abstract(recv->cast<CNodePtr>()->inputs()[1]->abstract());
        func_graph_->manager()->SetEdge(recv, 1, depend);
      }
      // Reset the make tuple node inputs for next segments in degrees.
      send_node_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
    }
  }

  // Eliminate nodes which should be launched by other processes by set output edge.
  for (auto &edge : comm_edges) {
    InterProcessOpPair send_recv_pair = edge.second;
    auto send_node = std::get<0>(send_recv_pair);
    auto recv_node = std::get<1>(send_recv_pair);
    auto user_node = std::get<2>(send_recv_pair);
    int user_node_index = std::get<3>(send_recv_pair);

    OperatorLabel send_label = node_labels_[send_node];
    OperatorLabel recv_label = node_labels_[recv_node];
    if (send_label == recv_label) {
      MS_LOG(EXCEPTION) << "The Send and Recv must have different label. But got Send: " << send_label.to_string()
                        << ", Recv: " << recv_label.to_string();
    }

    if (recv_label == this_process_label_) {
      func_graph_->manager()->SetEdge(user_node, user_node_index, recv_node);
    }
  }
}

void GraphSplitter::DumpDistributedGraph(const InterProcessOpEdgesInfo &comm_edges) {
  // Traverse all the segments to add Depend for this process's graph.
  for (const auto &edge : comm_edges) {
    auto send_recv_pair = edge.second;
    auto send_node = std::get<0>(send_recv_pair);
    auto recv_node = std::get<1>(send_recv_pair);
    auto user_node = std::get<2>(send_recv_pair);
    auto user_node_index = std::get<3>(send_recv_pair);
    func_graph_->manager()->SetEdge(recv_node, 1, send_node);
    func_graph_->manager()->SetEdge(user_node, user_node_index, recv_node);
  }
  MS_LOG(INFO) << "Cut graph without eliminating nodes.";
  draw::Draw("single_node_graph.dot", func_graph_);
}

void GraphSplitter::ProcessForSplittedOptimizer() {
  // Judge the node role number validation.
  uint32_t worker_num = ClusterContext::instance()->node_num(distributed::kEnvRoleOfWorker);
  if (worker_num == 0) {
    MS_LOG(EXCEPTION) << "In PS mode, worker number should be greater than 0.";
  }
  uint32_t server_num = ClusterContext::instance()->node_num(distributed::kEnvRoleOfServer);
  if (server_num == 0) {
    MS_LOG(EXCEPTION) << "In PS mode, server number should be greater than 0.";
  }
  // Only multiple worker scenario needs this optimizer.
  if (worker_num < kNeedGradAccumWorkerNum) {
    return;
  }

  MS_EXCEPTION_IF_NULL(func_graph_);
  auto return_node = func_graph_->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  std::vector<AnfNodePtr> nodes = FuncGraph::TopoSort(return_node);
  std::vector<CNodePtr> ps_optimizer_node_list = FilterPSOptimizerList(nodes);
  for (const auto &ps_optimizer : ps_optimizer_node_list) {
    MS_EXCEPTION_IF_NULL(ps_optimizer);

    // Load attributes for this optimizer.
    size_t gradient_index = common::AnfAlgo::HasNodeAttr(kAttrGradientInputIndex, ps_optimizer)
                              ? common::AnfAlgo::GetNodeAttr<int64_t>(ps_optimizer, kAttrGradientInputIndex)
                              : UINT64_MAX;
    size_t indices_index = common::AnfAlgo::HasNodeAttr(kAttrIndicesInputIndex, ps_optimizer)
                             ? common::AnfAlgo::GetNodeAttr<int64_t>(ps_optimizer, kAttrIndicesInputIndex)
                             : UINT64_MAX;
    std::string gradient_type = (common::AnfAlgo::HasNodeAttr(kAttrGradientType, ps_optimizer))
                                  ? common::AnfAlgo::GetNodeAttr<std::string>(ps_optimizer, kAttrGradientType)
                                  : kDenseGradient;
    if (kGradTypeToAccumOpName.count(gradient_type) == 0) {
      MS_LOG(EXCEPTION) << "The gradient type " << gradient_type << " is invalid.";
    }

    for (size_t i = 0; i < common::AnfAlgo::GetInputNum(ps_optimizer); i++) {
      auto input = common::AnfAlgo::GetInputNode(ps_optimizer, i);
      // If the input is not a cnode, no inter-process edge is added so no node with multiple inputs should be created.
      if (!input->isa<CNode>()) {
        continue;
      }

      if (i == gradient_index) {
        // Create the node to replace origin gradient which could be a RealDiv node.
        auto grad_accum_nodes = CreateNodesForGradAccumulation(
          input, (role_ == distributed::kEnvRoleOfWorker) ? rank_id_ : 0, gradient_type, worker_num);

        const auto &accum_node = grad_accum_nodes.first;
        const auto &real_div_node = grad_accum_nodes.second;
        func_graph_->manager()->SetEdge(ps_optimizer, i + 1, real_div_node);
        node_labels_[accum_node] = node_labels_[ps_optimizer];
        node_labels_[real_div_node] = node_labels_[ps_optimizer];
      } else if (i == indices_index) {
        // Create the node to replace origin indices.
        AnfNodePtr new_indices_input = CreateManyToOneNodeOnPServer(
          kConcatOpName, input, (role_ == distributed::kEnvRoleOfWorker) ? rank_id_ : 0, worker_num);

        func_graph_->manager()->SetEdge(ps_optimizer, i + 1, new_indices_input);
        node_labels_[new_indices_input] = node_labels_[ps_optimizer];
      } else {
        AnfNodePtr new_input = CreateManyToOneNodeOnPServer(
          prim::kMakeTuple, input, (role_ == distributed::kEnvRoleOfWorker) ? rank_id_ : 0, worker_num);
        auto tuple_abstract = new_input->abstract()->cast<abstract::AbstractTuplePtr>();

        auto mock_value = NewValueNode(MakeValue((int64_t)0));
        MS_EXCEPTION_IF_NULL(mock_value);

        std::vector<AnfNodePtr> tuple_get_item_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kTupleGetItem)),
                                                         new_input, mock_value};
        auto tuple_get_item_node = func_graph_->NewCNode(tuple_get_item_inputs);
        tuple_get_item_node->set_abstract(tuple_abstract->elements()[0]);

        func_graph_->manager()->SetEdge(ps_optimizer, i + 1, tuple_get_item_node);
        node_labels_[new_input] = node_labels_[ps_optimizer];
        node_labels_[tuple_get_item_node] = node_labels_[ps_optimizer];
      }
    }
  }
}

std::pair<CNodePtr, CNodePtr> GraphSplitter::CreateNodesForGradAccumulation(const AnfNodePtr &gradient_input,
                                                                            size_t gradient_input_index,
                                                                            const std::string &gradient_type,
                                                                            size_t total_gradient_number) {
  MS_EXCEPTION_IF_NULL(gradient_input);

  if (kGradTypeToAccumOpName.count(gradient_type) == 0) {
    MS_LOG(EXCEPTION) << "The gradient type " << gradient_type << " is invalid.";
  }
  const std::string &accum_node_name = kGradTypeToAccumOpName.at(gradient_type);
  auto grad_accum_node =
    CreateManyToOneNodeOnPServer(accum_node_name, gradient_input, gradient_input_index, total_gradient_number);
  MS_EXCEPTION_IF_NULL(grad_accum_node);

  CNodePtr real_div_node = CreateGradMeanNode(grad_accum_node, total_gradient_number);
  MS_EXCEPTION_IF_NULL(real_div_node);
  return std::make_pair(grad_accum_node, real_div_node);
}

CNodePtr GraphSplitter::CreateManyToOneNodeOnPServer(const std::string &many_to_one_node_name,
                                                     const AnfNodePtr &real_input, size_t index_of_real_input,
                                                     uint32_t total_inputs_number) {
  if (index_of_real_input >= total_inputs_number) {
    MS_LOG(EXCEPTION) << "The index of real input for " << many_to_one_node_name << " " << index_of_real_input
                      << " is greater or equal to worker number " << total_inputs_number;
  }

  // Step 1: Create multiple inputs of new node including extra nodes.
  std::vector<AnfNodePtr> new_node_inputs;
  new_node_inputs.resize(total_inputs_number);
  std::vector<AnfNodePtr> mock_node_inputs = {NewValueNode(
    std::make_shared<Primitive>(IsPrimitiveCNode(real_input, prim::kPrimUpdateState) ? "UpdateState" : "mock"))};
  for (size_t i = 0; i < new_node_inputs.size(); i++) {
    new_node_inputs[i] = func_graph_->NewCNode(mock_node_inputs);
    MS_EXCEPTION_IF_NULL(new_node_inputs[i]);
    new_node_inputs[i]->set_abstract(real_input->abstract());
    new_node_inputs[i]->cast<CNodePtr>()->set_fullname_with_scope(real_input->fullname_with_scope());

    // Set operator label for new node's inputs.
    OperatorLabel input_label = {SizeToUint(i), distributed::kEnvRoleOfWorker};
    node_labels_[new_node_inputs[i]] = input_label;
  }
  new_node_inputs[index_of_real_input] = real_input;

  // Step 2: Create the new node.
  auto new_node_prim = NewValueNode(std::make_shared<Primitive>(many_to_one_node_name));
  new_node_inputs.insert(new_node_inputs.begin(), new_node_prim);

  auto new_node = func_graph_->NewCNode(new_node_inputs);
  MS_EXCEPTION_IF_NULL(new_node);

  // Step 3: Set the new node's abstract.
  if (many_to_one_node_name == kConcatOpName) {
    auto origin_abs = real_input->abstract()->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(origin_abs);

    auto new_abs = origin_abs->Clone()->cast<abstract::AbstractTensorPtr>();
    ShapeVector new_shape = new_abs->shape()->shape();
    new_shape[0] = new_shape[0] * total_inputs_number;
    new_abs->shape()->set_shape(new_shape);
    new_node->set_abstract(new_abs);

    // Concat node must have attribute "axis" or kernel building will fail.
    size_t axis_index = 0;
    common::AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue(UlongToLong(axis_index)), new_node);
  } else if (many_to_one_node_name == prim::kMakeTuple) {
    AbstractBasePtrList abstract_list = {};
    std::for_each(std::advance(new_node_inputs.begin(), 1), new_node_inputs.end(),
                  [&](const auto &input) { abstract_list.emplace_back(input->abstract()); });
    new_node->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
  } else {
    new_node->set_abstract(real_input->abstract());
  }
  return new_node;
}

std::vector<CNodePtr> GraphSplitter::FilterPSOptimizerList(const std::vector<AnfNodePtr> &nodes) {
  std::vector<CNodePtr> ps_optim_list = {};
  for (const auto &node : nodes) {
    if (!node->isa<CNode>()) {
      continue;
    }
    const auto &cnode = node->cast<CNodePtr>();
    if (common::AnfAlgo::HasNodeAttr(kAttrUpdateParameter, cnode)) {
      ps_optim_list.emplace_back(cnode);
    }
  }
  return ps_optim_list;
}

AnfNodePtr GraphSplitter::CreateGradAccumNode(const CNodePtr &ps_optimizer, uint32_t grad_count) {
  MS_EXCEPTION_IF_NULL(ps_optimizer);
  size_t gradient_input_index =
    LongToUlong(common::AnfAlgo::GetNodeAttr<int64_t>(ps_optimizer, kAttrGradientInputIndex));
  auto real_grad_input_node =
    common::AnfAlgo::VisitKernel(common::AnfAlgo::GetInputNode(ps_optimizer, gradient_input_index), 0).first;

  // Get the gradients accumulating node name. Default: dense.
  std::string gradient_type = (common::AnfAlgo::HasNodeAttr(kAttrGradientType, ps_optimizer))
                                ? common::AnfAlgo::GetNodeAttr<std::string>(ps_optimizer, kAttrGradientType)
                                : kDenseGradient;
  if (kGradTypeToAccumOpName.count(gradient_type) == 0) {
    MS_LOG(EXCEPTION) << "The gradient type " << gradient_type << " is invalid.";
  }
  std::string grad_accum_node_name = kGradTypeToAccumOpName.at(gradient_type);

  uint32_t real_input_index = (role_ == distributed::kEnvRoleOfWorker) ? rank_id_ : 0;
  auto grad_accum_node = CreateNodeForPS(grad_accum_node_name, real_grad_input_node, real_input_index, grad_count);
  MS_EXCEPTION_IF_NULL(grad_accum_node);

  // Update accumulator's output abstract.
  auto origin_grad_abs = real_grad_input_node->abstract()->cast<abstract::AbstractTensorPtr>();
  ;
  ShapeVector origin_shape = origin_grad_abs->shape()->shape();
  if (gradient_type == kSparseGradient) {
    origin_shape[0] = origin_shape[0] * grad_count;
  }
  origin_grad_abs->shape()->set_shape(origin_shape);
  grad_accum_node->set_abstract(origin_grad_abs);

  return grad_accum_node;
}

CNodePtr GraphSplitter::CreateGradMeanNode(const AnfNodePtr &gradient, size_t divisor) {
  MS_EXCEPTION_IF_NULL(gradient);

  // Step 1: Create the value node of divisor. The divisor's value is worker number.
  auto addn_abstract = gradient->abstract()->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(addn_abstract);
  auto divisor_tensor =
    std::make_shared<tensor::Tensor>(1 / static_cast<double>(divisor), addn_abstract->element()->BuildType());
  MS_EXCEPTION_IF_NULL(divisor_tensor);
  auto divisor_value_node = NewValueNode(divisor_tensor);
  MS_EXCEPTION_IF_NULL(divisor_value_node);
  divisor_value_node->set_abstract(divisor_tensor->ToAbstract());

  // Step 2: Create RealDiv node.
  std::vector<AnfNodePtr> real_div_inputs = {NewValueNode(std::make_shared<Primitive>(kMulOpName)), gradient,
                                             divisor_value_node};
  CNodePtr real_div_node = func_graph_->NewCNode(real_div_inputs);
  MS_EXCEPTION_IF_NULL(real_div_node);
  real_div_node->set_abstract(gradient->abstract());
  return real_div_node;
}

AnfNodePtr GraphSplitter::CreateUMonadMakeTupleNode(const CNodePtr &ps_optimizer, uint32_t umonad_count) {
  MS_EXCEPTION_IF_NULL(ps_optimizer);

  size_t umonad_index = common::AnfAlgo::GetInputNum(ps_optimizer) - 1;
  auto real_umonad_input_node = common::AnfAlgo::GetInputNode(ps_optimizer, umonad_index);

  uint32_t real_input_index = (role_ == distributed::kEnvRoleOfWorker) ? rank_id_ : 0;
  return CreateNodeForPS(prim::kMakeTuple, real_umonad_input_node, real_input_index, umonad_count);
}

AnfNodePtr GraphSplitter::CreateDenseGradAccumForPS(const AnfNodePtr &real_grad_input, size_t index_of_real_grad_input,
                                                    uint32_t worker_num) {
  if (index_of_real_grad_input >= worker_num) {
    MS_LOG(EXCEPTION) << "The index of grad input for AddN " << index_of_real_grad_input
                      << " is greater or equal to worker number " << worker_num;
  }

  // Step 1: Create multiple inputs of AddN including extra mock nodes.
  std::vector<AnfNodePtr> addn_inputs;
  addn_inputs.resize(worker_num);
  std::vector<AnfNodePtr> mock_node_inputs = {NewValueNode(std::make_shared<Primitive>("mock"))};
  for (size_t i = 0; i < addn_inputs.size(); i++) {
    addn_inputs[i] = func_graph_->NewCNode(mock_node_inputs);
    MS_EXCEPTION_IF_NULL(addn_inputs[i]);
    addn_inputs[i]->set_abstract(real_grad_input->abstract());
    addn_inputs[i]->cast<CNodePtr>()->set_fullname_with_scope(real_grad_input->fullname_with_scope());

    // Set operator label for AddN inputs.
    OperatorLabel input_label = {SizeToUint(i), distributed::kEnvRoleOfWorker};
    node_labels_[addn_inputs[i]] = input_label;
  }
  addn_inputs[index_of_real_grad_input] = real_grad_input;

  // Step 2: Create AddN node.
  auto addn_prim = NewValueNode(std::make_shared<Primitive>(kAddNOpName));
  addn_inputs.insert(addn_inputs.begin(), addn_prim);

  auto addn_node = func_graph_->NewCNode(addn_inputs);
  MS_EXCEPTION_IF_NULL(addn_node);
  addn_node->set_abstract(real_grad_input->abstract());
  return addn_node;
}

AnfNodePtr GraphSplitter::CreateMakeTupleForPS(const AnfNodePtr &real_input, size_t index_of_real_input,
                                               uint32_t worker_num) {
  if (index_of_real_input >= worker_num) {
    MS_LOG(EXCEPTION) << "The index of grad input for AddN " << index_of_real_input
                      << " is greater or equal to worker number " << worker_num;
  }

  // Step 1: Create multiple inputs of MakeTuple including extra mock nodes.
  std::vector<AnfNodePtr> make_tuple_inputs;
  make_tuple_inputs.resize(worker_num);
  std::vector<AnfNodePtr> mock_node_inputs = {NewValueNode(std::make_shared<Primitive>("UpdateState"))};
  for (size_t i = 0; i < make_tuple_inputs.size(); i++) {
    make_tuple_inputs[i] = func_graph_->NewCNode(mock_node_inputs);
    MS_EXCEPTION_IF_NULL(make_tuple_inputs[i]);
    make_tuple_inputs[i]->set_abstract(real_input->abstract());
    make_tuple_inputs[i]->cast<CNodePtr>()->set_fullname_with_scope(real_input->fullname_with_scope());

    // Set operator label for MakeTuple inputs.
    OperatorLabel input_label = {SizeToUint(i), distributed::kEnvRoleOfWorker};
    node_labels_[make_tuple_inputs[i]] = input_label;
  }
  make_tuple_inputs[index_of_real_input] = real_input;

  // Step 2: Create MakeTuple node.
  auto make_tuple_prim = NewValueNode(std::make_shared<Primitive>(prim::kMakeTuple));
  make_tuple_inputs.insert(make_tuple_inputs.begin(), make_tuple_prim);

  auto make_tuple_node = func_graph_->NewCNode(make_tuple_inputs);
  MS_EXCEPTION_IF_NULL(make_tuple_node);
  make_tuple_node->set_abstract(real_input->abstract());
  return make_tuple_node;
}

AnfNodePtr GraphSplitter::CreateNodeForPS(const std::string &node_name, const AnfNodePtr &real_input,
                                          size_t index_of_real_input, uint32_t worker_num) {
  if (index_of_real_input >= worker_num) {
    MS_LOG(EXCEPTION) << "The index of grad input for " << node_name << " " << index_of_real_input
                      << " is greater or equal to worker number " << worker_num;
  }

  // Step 1: Create multiple inputs of new node including extra nodes.
  std::vector<AnfNodePtr> new_node_inputs;
  new_node_inputs.resize(worker_num);
  std::vector<AnfNodePtr> mock_node_inputs = {NewValueNode(
    std::make_shared<Primitive>(IsPrimitiveCNode(real_input, prim::kPrimUpdateState) ? "UpdateState" : "mock"))};
  for (size_t i = 0; i < new_node_inputs.size(); i++) {
    new_node_inputs[i] = func_graph_->NewCNode(mock_node_inputs);
    MS_EXCEPTION_IF_NULL(new_node_inputs[i]);
    new_node_inputs[i]->set_abstract(real_input->abstract());
    new_node_inputs[i]->cast<CNodePtr>()->set_fullname_with_scope(real_input->fullname_with_scope());

    // Set operator label for new node's inputs.
    OperatorLabel input_label = {SizeToUint(i), distributed::kEnvRoleOfWorker};
    node_labels_[new_node_inputs[i]] = input_label;
  }
  new_node_inputs[index_of_real_input] = real_input;

  // Step 2: Create the new node.
  auto new_node_prim = NewValueNode(std::make_shared<Primitive>(node_name));
  new_node_inputs.insert(new_node_inputs.begin(), new_node_prim);

  auto new_node = func_graph_->NewCNode(new_node_inputs);
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_abstract(real_input->abstract());
  return new_node;
}

OperatorLabel GraphSplitter::GetSplitLabel(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    MS_LOG(EXCEPTION) << "Only CNode has distributed split label.";
  }
  CNodePtr cnode = node->cast<CNodePtr>();
  auto prim_node = cnode->input(0);
  if (IsValueNode<Primitive>(prim_node)) {
    auto prim = GetValueNode<PrimitivePtr>(prim_node);
    MS_EXCEPTION_IF_NULL(prim);
    if (prim->HasAttr(distributed::kOpLabelRankId) && prim->HasAttr(distributed::kOpLabelRole)) {
      MS_LOG(INFO) << "CNode which has distributed split label: " << cnode->fullname_with_scope();
      uint32_t rank_id = static_cast<uint32_t>(GetValue<int64_t>(prim->GetAttr(distributed::kOpLabelRankId)));
      std::string ms_role = GetValue<std::string>(prim->GetAttr(distributed::kOpLabelRole));
      return {rank_id, ms_role};
    }
  }
  return default_label_;
}

InterProcessOpEdgesInfo GraphSplitter::GenerateInterProcessOpsForNodeInputs(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(func_graph_);
  MS_EXCEPTION_IF_NULL(node);
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  InterProcessOpEdgesInfo comm_edges = {};
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    auto input_i = cnode->inputs()[i];
    MS_EXCEPTION_IF_NULL(input_i);

    // If the input's not a cnode, or its label is the same as this node's, there's no need to add communication nodes.
    if (!input_i->isa<CNode>() || IsNodesWithSameLabel(input_i, cnode)) {
      continue;
    }

    InterProcessOpEdge edge = {input_i, node_labels_[input_i], cnode, node_labels_[cnode]};
    auto send_node = GenerateSendNode(edge);
    MS_EXCEPTION_IF_NULL(send_node);
    auto recv_node = GenerateRecvNode(edge);
    MS_EXCEPTION_IF_NULL(recv_node);
    // The label should be the same as the node which Receives the 'input'.
    node_labels_[recv_node] = edge.dst_label;

    auto comm_node_pair = std::make_tuple(send_node, recv_node, cnode, SizeToInt(i));
    (void)comm_edges.insert(std::make_pair(edge, comm_node_pair));
  }
  return comm_edges;
}

CNodePtr GraphSplitter::GenerateSendNode(const InterProcessOpEdge &inter_process_edge) {
  const auto &src_node = inter_process_edge.src_node;
  const auto &dst_node = inter_process_edge.dst_node;
  MS_EXCEPTION_IF_NULL(src_node);
  MS_EXCEPTION_IF_NULL(dst_node);

  std::vector<AnfNodePtr> send_inputs = {NewValueNode(std::make_shared<Primitive>(kRpcSendOpName))};
  ValueNodePtr mock_value = nullptr;
  if (IsPrimitiveCNode(src_node, prim::kPrimUpdateState)) {
    mock_value = GenerateMockValueNode(false);
    send_inputs.push_back(mock_value);
    send_inputs.push_back(src_node);
  } else {
    send_inputs.push_back(src_node);
    mock_value = GenerateMockValueNode(true, src_node);
  }
  CNodePtr send_node = func_graph_->NewCNode(send_inputs);
  MS_EXCEPTION_IF_NULL(send_node);
  send_node->set_abstract(mock_value->abstract());

  // The label should be the same as the node which will 'launch' Send node.
  node_labels_[send_node] = inter_process_edge.src_label;

  SetSendNodeAttr(send_node, inter_process_edge);
  return send_node;
}

CNodePtr GraphSplitter::GenerateRecvNode(const InterProcessOpEdge &inter_process_edge) {
  const auto &src_node = inter_process_edge.src_node;
  const auto &dst_node = inter_process_edge.dst_node;
  MS_EXCEPTION_IF_NULL(src_node);
  MS_EXCEPTION_IF_NULL(dst_node);

  std::vector<AnfNodePtr> recv_inputs = {NewValueNode(std::make_shared<Primitive>(kRpcRecvOpName))};
  CNodePtr recv_node = nullptr;
  AbstractBasePtr recv_node_abs = nullptr;
  if (IsPrimitiveCNode(src_node, prim::kPrimUpdateState)) {
    ValuePtr monad_value = nullptr;
    if (HasAbstractUMonad(src_node)) {
      monad_value = kUMonad;
    } else if (HasAbstractIOMonad(src_node)) {
      monad_value = kIOMonad;
    } else {
      MS_LOG(EXCEPTION) << "The src_node is PrimUpdateState must have monad abstract.";
    }
    auto monad_input = NewValueNode(monad_value);
    monad_input->set_abstract(monad_value->ToAbstract());
    recv_inputs.push_back(monad_input);
    recv_node_abs = src_node->abstract();
  } else {
    if (src_node->isa<CNode>() && common::AnfAlgo::HasNodeAttr(kAttrUpdateParameter, src_node->cast<CNodePtr>()) &&
        common::AnfAlgo::HasNodeAttr(kAttrParameterInputIndex, src_node->cast<CNodePtr>())) {
      int64_t parameter_index = common::AnfAlgo::GetNodeAttr<int64_t>(src_node, kAttrParameterInputIndex);
      auto kernel_with_index =
        common::AnfAlgo::VisitKernel(common::AnfAlgo::GetInputNode(src_node->cast<CNodePtr>(), parameter_index), 0);
      auto param_node = kernel_with_index.first;
      recv_inputs.push_back(param_node);
      recv_node_abs = param_node->abstract();
    } else {
      auto mock_value = GenerateMockValueNode(true, src_node);
      MS_EXCEPTION_IF_NULL(mock_value);
      recv_inputs.push_back(mock_value);
      recv_node_abs = src_node->abstract();
    }
  }
  recv_node = func_graph_->NewCNode(recv_inputs);
  MS_EXCEPTION_IF_NULL(recv_node);
  recv_node->set_abstract(recv_node_abs);

  // The label should be the same as the node which Receives the 'input'.
  node_labels_[recv_node] = inter_process_edge.dst_label;

  SetRecvNodeAttr(recv_node, inter_process_edge);
  return recv_node;
}

void GraphSplitter::SetSendNodeAttr(const AnfNodePtr &send_node, const InterProcessOpEdge &inter_process_edge) {
  const auto &send_src_node = inter_process_edge.src_node;
  const auto &send_dst_node = inter_process_edge.dst_node;
  MS_EXCEPTION_IF_NULL(send_src_node);
  MS_EXCEPTION_IF_NULL(send_dst_node);
  MS_EXCEPTION_IF_NULL(send_node);

  std::string src_node_name = send_src_node->fullname_with_scope();
  std::string dst_node_name = send_dst_node->fullname_with_scope();

  // These attributes are the inter-process edge information.
  std::vector<uint32_t> dst_ranks = {inter_process_edge.dst_label.rank_id};
  common::AnfAlgo::SetNodeAttr(kAttrSendDstRanks, MakeValue(dst_ranks), send_node);
  std::vector<std::string> dst_roles = {inter_process_edge.dst_label.ms_role};
  common::AnfAlgo::SetNodeAttr(kAttrSendDstRoles, MakeValue(dst_roles), send_node);

  common::AnfAlgo::SetNodeAttr(kAttrSendSrcNodeName, MakeValue(src_node_name), send_node);
  common::AnfAlgo::SetNodeAttr(kAttrSendDstNodeName, MakeValue(dst_node_name), send_node);
  common::AnfAlgo::SetNodeAttr(kAttrInterProcessEdgeName, MakeValue(inter_process_edge.to_string()), send_node);

  // Set send node to CPU for now.
  common::AnfAlgo::SetNodeAttr(kAttrPrimitiveTarget, MakeValue(kCPUDevice), send_node);
}

void GraphSplitter::SetRecvNodeAttr(const AnfNodePtr &recv_node, const InterProcessOpEdge &inter_process_edge) {
  const auto &recv_src_node = inter_process_edge.src_node;
  const auto &recv_dst_node = inter_process_edge.dst_node;
  MS_EXCEPTION_IF_NULL(recv_src_node);
  MS_EXCEPTION_IF_NULL(recv_dst_node);
  MS_EXCEPTION_IF_NULL(recv_node);

  std::string src_node_name = recv_src_node->fullname_with_scope();
  std::string dst_node_name = recv_dst_node->fullname_with_scope();
  if (node_labels_.count(recv_src_node) == 0) {
    MS_LOG(EXCEPTION) << "Recv from node " << src_node_name << " has no operator label.";
  }

  // These attributes are the inter-process edge information.
  std::vector<uint32_t> src_ranks = {inter_process_edge.src_label.rank_id};
  common::AnfAlgo::SetNodeAttr(kAttrRecvSrcRanks, MakeValue(src_ranks), recv_node);
  std::vector<std::string> src_roles = {inter_process_edge.src_label.ms_role};
  common::AnfAlgo::SetNodeAttr(kAttrRecvSrcRoles, MakeValue(src_roles), recv_node);

  common::AnfAlgo::SetNodeAttr(kAttrRecvSrcNodeName, MakeValue(src_node_name), recv_node);
  common::AnfAlgo::SetNodeAttr(kAttrRecvDstNodeName, MakeValue(dst_node_name), recv_node);
  common::AnfAlgo::SetNodeAttr(kAttrInterProcessEdgeName, MakeValue(inter_process_edge.to_string()), recv_node);

  // Set recv node to CPU for now.
  common::AnfAlgo::SetNodeAttr(kAttrPrimitiveTarget, MakeValue(kCPUDevice), recv_node);
}

std::vector<AnfNodePtr> GraphSplitter::FindInterProcessInDegree(const std::vector<AnfNodePtr> &nodes,
                                                                const InterProcessOpEdgesInfo &comm_edges) {
  std::vector<AnfNodePtr> results = {};
  for (auto &n : nodes) {
    if (!n->isa<CNode>()) {
      continue;
    }

    CNodePtr cnode = n->cast<CNodePtr>();
    for (size_t i = 1; i < cnode->inputs().size(); i++) {
      auto input_i = cnode->inputs()[i];
      InterProcessOpEdge edge = {input_i, node_labels_[input_i], cnode, node_labels_[cnode]};
      if (comm_edges.count(edge) != 0 && edge.src_label == this_process_label_) {
        MS_LOG(INFO) << edge.to_string() << " is a communication edge.";
        auto comm_node_pair = comm_edges.at(edge);
        (void)results.emplace_back(std::get<0>(comm_node_pair));
      }
    }
  }
  return results;
}

std::vector<AnfNodePtr> GraphSplitter::FindInterProcessOutDegree(const std::vector<AnfNodePtr> &nodes,
                                                                 const InterProcessOpEdgesInfo &comm_edges) {
  std::vector<AnfNodePtr> results = {};
  for (auto &n : nodes) {
    if (!n->isa<CNode>()) {
      continue;
    }

    CNodePtr cnode = n->cast<CNodePtr>();
    auto users = func_graph_->manager()->node_users()[cnode];
    for (auto &u : users) {
      auto user_node = u.first->cast<CNodePtr>();
      InterProcessOpEdge edge = {cnode, node_labels_[cnode], user_node, node_labels_[user_node]};
      if (comm_edges.count(edge) != 0 && edge.dst_label == this_process_label_) {
        MS_LOG(INFO) << edge.to_string() << " is a communication edge.";
        auto comm_node_pair = comm_edges.at(edge);
        (void)results.emplace_back(std::get<1>(comm_node_pair));
      }
    }
  }
  return results;
}

bool GraphSplitter::IsNodesWithSameLabel(const AnfNodePtr &node1, const AnfNodePtr &node2) {
  if (node_labels_.count(node1) == 0 || node_labels_.count(node2) == 0) {
    MS_LOG(EXCEPTION) << "Either 'node1': " << node1->fullname_with_scope()
                      << " or 'node2': " << node2->fullname_with_scope() << " is not marked with split label.";
  }
  return node_labels_[node1] == node_labels_[node2];
}

ValueNodePtr GraphSplitter::GenerateMockValueNode(bool use_origin_node, const AnfNodePtr &origin_node) {
  tensor::TensorPtr mock_tensor = nullptr;
  if (use_origin_node) {
    MS_EXCEPTION_IF_NULL(origin_node);
    abstract::AbstractTensorPtr origin_abstract;
    if (origin_node->abstract()->isa<abstract::AbstractTuple>()) {
      auto get_one_tuple_element = origin_node->abstract()->cast<abstract::AbstractTuplePtr>()->elements()[0];
      origin_abstract = get_one_tuple_element->cast<abstract::AbstractTensorPtr>();
    } else {
      origin_abstract = origin_node->abstract()->cast<abstract::AbstractTensorPtr>();
    }
    MS_EXCEPTION_IF_NULL(origin_abstract);
    mock_tensor = std::make_shared<tensor::Tensor>(origin_abstract->element()->BuildType()->type_id(),
                                                   origin_abstract->shape()->shape());
    MS_EXCEPTION_IF_NULL(mock_tensor);
  } else {
    mock_tensor = std::make_shared<tensor::Tensor>(1.0);
    MS_EXCEPTION_IF_NULL(mock_tensor);
  }

  auto mock_value = NewValueNode(mock_tensor);
  MS_EXCEPTION_IF_NULL(mock_value);
  mock_value->set_abstract(mock_tensor->ToAbstract());
  return mock_value;
}
}  // namespace parallel
}  // namespace mindspore
