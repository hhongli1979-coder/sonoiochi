/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ffts_plus/partition/graph_partition.h"
#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <stack>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "ir/func_graph.h"
#include "include/common/debug/anf_ir_dump.h"
#include "ops/core_ops.h"

namespace mindspore::opt {
namespace {
constexpr auto kEnd = "End";
constexpr auto kPlaceHolder = "Placeholder";
constexpr auto kAttrAdditionalNode = "additional_node";
constexpr size_t kEndInputNodeIndex = 1;
constexpr size_t kEndInputSize = 2;
std::set<int> supported_ffts_plus_kernel_type{TBE_KERNEL};

}  // namespace

std::vector<KernelGraphPtr> GraphPartition::Partition(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start Partition, graph id: " << root_graph->graph_id();
#ifdef ENABLE_DUMP_IR
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    std::ostringstream oss;
    oss << "ffts_optimization/hwopt_d_ffts_before_graph_partition_" + std::to_string(root_graph->graph_id()) + ".ir";
    DumpIR(oss.str(), root_graph, true);
  }
#endif
  Initialize(root_graph);
  MarkCluster(root_graph);
  SplitSubGraph(root_graph);
  SetSubGraphInfo(root_graph);
#ifdef ENABLE_DUMP_IR
  DumpAllGraph(root_graph);
#endif
  // TODO(jiaorui): debug function, remember to delete
  PrintAllCluster();
  MS_LOG(INFO) << "End Partition.";
  return GetFFTSPlusSupportedGraphs();
}

// Initialize cluster: create new cluster for each node in graph and initialize the relation between clusters according
// to the relations of nodes.
void GraphPartition::Initialize(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start Initialize, graph id: " << root_graph->graph_id();
  auto node_list = TopoSort(root_graph->get_return());
  size_t node_index = 0;
  for (const auto &node : node_list) {
    // step 1: create new cluster for each node
    auto cluster = std::make_shared<Cluster>(node_index, GetClusterType(node));
    cluster->node_list_.push_back(node);
    // step 2: set cluster's in_cluster and out_cluster
    if (node->isa<CNode>()) {
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      for (const auto &input : cnode->inputs()) {
        auto result = graph_info_.node_to_cluster_.find(input);
        if (result != graph_info_.node_to_cluster_.end()) {
          cluster->in_cluster_.insert(result->second->index_);
          result->second->out_cluster_.insert(node_index);
        } else {
          MS_LOG(EXCEPTION) << "Can not find node in node_to_cluster_, node: " << input->fullname_with_scope();
        }
      }
    }
    graph_info_.node_to_cluster_[node] = cluster;
    graph_info_.clusters_[node_index] = cluster;
    node_index++;
  }
  MS_LOG(INFO) << "End Initialize.";
}

void GraphPartition::MarkCluster(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start MakeCluster, graph id: " << root_graph->graph_id();
  auto cluster_size = graph_info_.clusters_.size();
  for (size_t cur_cluster_index = 0; cur_cluster_index < cluster_size; cur_cluster_index++) {
    auto cur_cluster = graph_info_.clusters_[cur_cluster_index];
    if (cur_cluster == nullptr) {
      MS_LOG(EXCEPTION) << "Can not find cluster " << cur_cluster_index;
    }
    auto copy_parent_cluster_indexes = cur_cluster->in_cluster_;
    std::vector<size_t> ordered_cluster;
    std::transform(copy_parent_cluster_indexes.begin(), copy_parent_cluster_indexes.end(),
                   std::back_inserter(ordered_cluster), [](size_t cluster_index) { return cluster_index; });
    std::sort(ordered_cluster.begin(), ordered_cluster.end(),
              [this](const size_t &cluster1_index, const size_t &cluster2_index) {
                return GetClusterByIndex(cluster1_index)->out_cluster_.size() <
                       GetClusterByIndex(cluster2_index)->out_cluster_.size();
              });
    auto merged_cluster = cur_cluster_index;
    for (const auto &parent_cluster_index : ordered_cluster) {
      if (IsMergeAble(parent_cluster_index, merged_cluster)) {
        MS_LOG(DEBUG) << "merge cluster " << parent_cluster_index << " and " << merged_cluster << "\n"
                      << DumpCluster(parent_cluster_index) << "\n"
                      << DumpCluster(merged_cluster);
        merged_cluster = MergeTwoClusters(parent_cluster_index, merged_cluster);
      }
    }
  }
  CheckCluster(root_graph);
  MS_LOG(INFO) << "End MakeCluster.";
}
void GraphPartition::CheckCluster(const KernelGraphPtr &root_graph) const {
  auto output_cluster =
    std::find_if(graph_info_.clusters_.begin(), graph_info_.clusters_.end(),
                 [](const std::pair<size_t, ClusterPtr> &cluster) { return cluster.second->out_cluster_.empty(); });
  if (output_cluster != graph_info_.clusters_.end()) {
    MS_LOG(DEBUG) << "Graph " << root_graph->graph_id()
                  << " output cluster is: " << DumpCluster(output_cluster->second);
  } else {
    MS_LOG(EXCEPTION) << "Cluster generation failed, there is no output cluster, graph id:" << root_graph->graph_id();
  }
}

bool GraphPartition::IsMergeAble(size_t parent_cluster_index, size_t child_cluster_index) {
  auto parent_cluster = graph_info_.clusters_[parent_cluster_index];
  auto child_cluster = graph_info_.clusters_[child_cluster_index];
  if ((parent_cluster == nullptr || parent_cluster->node_list_.empty()) ||
      (child_cluster == nullptr || child_cluster->node_list_.empty())) {
    MS_LOG(WARNING) << "Parent cluster " << parent_cluster_index << " and child cluster " << child_cluster_index
                    << " is null or their node_list_ is empty.";
    return false;
  }
  if (!IsMergeAbleByClusterType(parent_cluster->cluster_type_, child_cluster->cluster_type_)) {
    return false;
  }
  RemoveEdge(parent_cluster_index, child_cluster_index);
  if (HasPath(parent_cluster_index, child_cluster_index, child_cluster_index)) {
    InsertEdge(parent_cluster_index, child_cluster_index);
    return false;
  }
  InsertEdge(parent_cluster_index, child_cluster_index);
  return true;
}

void GraphPartition::RemoveEdge(size_t parent_cluster_index, size_t child_cluster_index) {
  if (parent_cluster_index >= child_cluster_index) {
    MS_LOG(WARNING) << "Parent cluster index " << parent_cluster_index << " is bigger than child cluster index "
                    << child_cluster_index;
  }

  if (!GetClusterByIndex(parent_cluster_index)->out_cluster_.erase(child_cluster_index)) {
    MS_LOG(WARNING) << "Remove edge failed, cluster " << parent_cluster_index
                    << "'s out_clusters don't contain cluster " << child_cluster_index;
  }
  if (!GetClusterByIndex(child_cluster_index)->in_cluster_.erase(parent_cluster_index)) {
    MS_LOG(WARNING) << "Remove edge failed, cluster " << child_cluster_index << "'s in_clusters don't contain cluster "
                    << parent_cluster_index;
  }
}

void GraphPartition::InsertEdge(size_t parent_cluster_index, size_t child_cluster_index) {
  if (parent_cluster_index == child_cluster_index) {
    MS_LOG(WARNING) << "The same cluster index " << parent_cluster_index << ", can not insert edge.";
    return;
  }
  if (parent_cluster_index > child_cluster_index) {
    MS_LOG(WARNING) << "Parent cluster index " << parent_cluster_index << " is bigger than child cluster index "
                    << child_cluster_index;
  }
  GetClusterByIndex(parent_cluster_index)->out_cluster_.insert(child_cluster_index);
  GetClusterByIndex(child_cluster_index)->in_cluster_.insert(parent_cluster_index);
}

bool GraphPartition::HasPath(size_t src_cluster_index, size_t dst_cluster_index, size_t upper) {
  if (GetClusterByIndex(src_cluster_index)->out_cluster_.empty() ||
      GetClusterByIndex(dst_cluster_index)->in_cluster_.empty()) {
    return false;
  }
  std::stack<size_t> cluster_index_stack;
  std::set<size_t> visited;
  cluster_index_stack.push(src_cluster_index);
  while (!cluster_index_stack.empty()) {
    auto cur_cluster_index = cluster_index_stack.top();
    cluster_index_stack.pop();
    if (!visited.insert(cur_cluster_index).second) {
      continue;
    }
    for (auto out_cluster_index : GetClusterByIndex(cur_cluster_index)->out_cluster_) {
      if (out_cluster_index == dst_cluster_index) {
        return true;
      }
      cluster_index_stack.push(out_cluster_index);
    }
  }
  return false;
}

size_t GraphPartition::MergeTwoClusters(size_t parent_index, size_t child_index) {
  auto big_cluster_index = parent_index > child_index ? parent_index : child_index;
  auto small_cluster_index = parent_index > child_index ? child_index : parent_index;
  auto big_cluster = GetClusterByIndex(big_cluster_index);
  auto small_cluster = GetClusterByIndex(small_cluster_index);

  for (auto &node : big_cluster->node_list_) {
    graph_info_.node_to_cluster_[node] = small_cluster;
  }

  // Merge big cluster node list to small cluster node list, at the same time, clear big cluster's node list
  small_cluster->node_list_.splice(small_cluster->node_list_.end(), big_cluster->node_list_);
  // Merge in_cluster and out_cluster
  RemoveEdge(parent_index, child_index);
  small_cluster->in_cluster_.insert(big_cluster->in_cluster_.begin(), big_cluster->in_cluster_.end());
  small_cluster->out_cluster_.insert(big_cluster->out_cluster_.begin(), big_cluster->out_cluster_.end());

  // update in/out cluster with big cluster
  for (auto in_cluster_index : big_cluster->in_cluster_) {
    auto in_cluster = GetClusterByIndex(in_cluster_index);
    in_cluster->out_cluster_.insert(small_cluster_index);
    in_cluster->out_cluster_.erase(big_cluster_index);
  }

  for (auto out_cluster_index : big_cluster->out_cluster_) {
    auto out_cluster = GetClusterByIndex(out_cluster_index);
    out_cluster->in_cluster_.insert(small_cluster_index);
    out_cluster->in_cluster_.erase(big_cluster_index);
  }

  // Set the cluster type to a higher limit type
  if (small_cluster->cluster_type_ == ClusterType::ANY) {
    small_cluster->cluster_type_ = big_cluster->cluster_type_;
  }
  graph_info_.clusters_[big_cluster_index] = small_cluster;
  MS_LOG(INFO) << "Merge two cluster " << parent_index << " and " << child_index << " to " << small_cluster_index;
  return small_cluster_index;
}

bool GraphPartition::IsMergeAbleByClusterType(ClusterType cluster_type1, ClusterType cluster_type2) {
  MS_LOG(DEBUG) << "cluster type1: " << cluster_type1 << ", cluster type2: " << cluster_type2;

  if (cluster_type1 == ClusterType::DATA || cluster_type2 == ClusterType::DATA) {
    return false;
  }

  if (cluster_type1 == cluster_type2) {
    return true;
  }

  if (cluster_type1 == ClusterType::ANY || cluster_type2 == ClusterType::ANY) {
    return true;
  }
  return false;
}

std::vector<KernelGraphPtr> GraphPartition::GetFFTSPlusSupportedGraphs() {
  std::vector<KernelGraphPtr> ffts_plus_supported_graphs;
  for (auto cluster_to_graph : graph_info_.cluster_to_subgraph_) {
    if (cluster_to_graph.first->cluster_type_ == ClusterType::FFTS_PLUS_SUPPORTED) {
      ffts_plus_supported_graphs.push_back(cluster_to_graph.second);
    }
  }
  return ffts_plus_supported_graphs;
}

void GraphPartition::SplitSubGraph(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start SplitSubGraph, graph id: " << root_graph->graph_id();
  auto manager = root_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  for (const auto &node : TopoSort(root_graph->get_return())) {
    auto cur_cluster = GetClusterByNode(node);
    // Don't create new graph for data node, and keep data node in root_graph.
    if (cur_cluster->cluster_type_ == ClusterType::DATA) {
      continue;
    }
    auto corresponding_graph = GetOrCreateKernelGraphForCluster(cur_cluster);
    corresponding_graph->set_manager(root_graph->manager());
    graph_info_.node_to_subgraph_[node] = corresponding_graph;

    auto cur_func_graph = node->func_graph();
    if (cur_func_graph == nullptr) {
      MS_LOG(WARNING) << "Node doesn't belong to any graph, use root graph as default. node:"
                      << node->fullname_with_scope();
      cur_func_graph = root_graph;
    }
    graph_info_.node_to_origin_graph[node] = cur_func_graph;
    node->set_func_graph(corresponding_graph);

    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto inputs = cnode->inputs();
    for (size_t i = 1; i < inputs.size(); i++) {
      auto parent_cluster = GetClusterByNode(inputs[i]);
      // Add place_holder and end for nodes belong to different cluster
      // Only create place_holder and end for CNode, data node ues original graph directly.
      if (parent_cluster != cur_cluster && parent_cluster->cluster_type_ != ClusterType::DATA) {
        AddPlaceHolderEnd(inputs[i], cnode, i);
      }
    }
  }
  MS_LOG(INFO) << "End SplitSubGraph.";
}

void GraphPartition::SetSubGraphInfo(const KernelGraphPtr &root_graph) {
  for (const auto &cluster_to_subgraph : graph_info_.cluster_to_subgraph_) {
    auto cluster = cluster_to_subgraph.first;
    auto sub_graph = cluster_to_subgraph.second;
    SetKernelGraphOutput(cluster, sub_graph, root_graph);
  }
}

// This function create output node for each graph and create relation in order to find all nodes by topological sort.
bool GraphPartition::SetKernelGraphOutput(const ClusterPtr &cluster, const KernelGraphPtr &sub_graph,
                                          const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(cluster);
  MS_EXCEPTION_IF_NULL(sub_graph);

  if (cluster->out_cluster_.empty()) {
    auto result = std::find_if(cluster->node_list_.begin(), cluster->node_list_.end(),
                               [&root_graph](const AnfNodePtr &node) { return node == root_graph->return_node(); });
    if (result != cluster->node_list_.end()) {
      sub_graph->set_return(root_graph->return_node());
      return true;
    } else {
      MS_LOG(EXCEPTION) << "Cluster's out_cluster is empty and node_list_ doesn't contain return node, Cluster Info:\n"
                        << DumpCluster(cluster);
    }
  }

  std::vector<AnfNodePtr> output_nodes;
  auto manager = sub_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  for (const auto &node : cluster->node_list_) {
    auto node_users = manager->node_users()[node];

    // If node is used by other graph, then return node.
    // node users contain End node.
    auto is_output =
      (std::find_if(node_users.begin(), node_users.end(), [](const std::pair<AnfNodePtr, size_t> &node_user) {
         return IsPrimitiveCNode(node_user.first, std::make_shared<Primitive>(kEnd));
       }) != node_users.end());
    if (is_output) {
      output_nodes.push_back(node);
    }
  }

  if (output_nodes.empty()) {
    MS_LOG(EXCEPTION) << "Output nodes is empty, can not create output for graph " << sub_graph->graph_id()
                      << ", Cluster Info:\n"
                      << DumpCluster(cluster);
  }

  output_nodes.insert(output_nodes.begin(), NewValueNode(std::make_shared<Primitive>(prim::kMakeTuple)));
  auto make_tuple = sub_graph->NewCNode(output_nodes);
  MS_EXCEPTION_IF_NULL(make_tuple);
  AnfUtils::SetNodeAttr(kAttrAdditionalNode, MakeValue(true), make_tuple);
  sub_graph->set_output(make_tuple);
  auto return_node = sub_graph->get_return();
  auto new_primitive = NewValueNode(std::make_shared<Primitive>(prim::kReturn));
  return_node->set_input(0, new_primitive);
  AnfUtils::SetNodeAttr(kAttrAdditionalNode, MakeValue(true), return_node);
  return true;
}

KernelGraphPtr GraphPartition::GetOrCreateKernelGraphForCluster(const ClusterPtr &cluster) {
  // TODO(jiaorui): graph_id
  static size_t graph_id = 100;
  if (graph_info_.cluster_to_subgraph_.find(cluster) != graph_info_.cluster_to_subgraph_.end()) {
    return graph_info_.cluster_to_subgraph_[cluster];
  }
  auto new_kernel_graph = std::make_shared<session::KernelGraph>();
  new_kernel_graph->set_graph_id(graph_id);
  graph_info_.cluster_to_subgraph_[cluster] = new_kernel_graph;
  graph_info_.sub_graphs_.insert(new_kernel_graph);
  graph_id++;
  return new_kernel_graph;
}

/*
 * A->B     A->End  Place_Holder->B
 */
bool GraphPartition::AddPlaceHolderEnd(const AnfNodePtr &src_node, const AnfNodePtr &dst_node, size_t input_index) {
  MS_EXCEPTION_IF_NULL(src_node);
  MS_EXCEPTION_IF_NULL(dst_node);
  MS_LOG(INFO) << "Start AddPlaceHolderEnd, src node: " << src_node->fullname_with_scope()
               << ", dst node: " << dst_node->fullname_with_scope();

  auto src_graph = GetGraphByNode(src_node);
  auto dst_graph = GetGraphByNode(dst_node);

  auto manager = src_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  std::vector<AnfNodePtr> end_inputs = {NewValueNode(std::make_shared<Primitive>(kEnd))};
  auto end_node = src_graph->NewCNode(end_inputs);
  end_node->set_abstract(dst_node->abstract());
  manager->AddEdge(end_node, src_node);

  //  std::vector<AnfNodePtr> place_holder_inputs = {NewValueNode(std::make_shared<Primitive>(kPlaceHolder))};
  //  auto place_holder_node = dst_graph->NewCNode(place_holder_inputs);
  //  place_holder_node->set_abstract(src_node->abstract());
  auto place_holder_node = dst_graph->NewParameter(src_node->abstract());
  auto name = src_node->fullname_with_scope();
  place_holder_node->set_name("pld_" + name.substr(name.rfind("/") + 1));
  manager->SetEdge(dst_node, input_index, place_holder_node);

  graph_info_.end_to_pld_[end_node] = place_holder_node;
  graph_info_.pld_to_end_[place_holder_node] = end_node;

  return true;
}

ClusterType GraphPartition::GetClusterType(const AnfNodePtr &node) const {
  ClusterType cluster_type = ClusterType::ANY;
  // data node: parameter and value node
  if (node->isa<ValueNode>() || node->isa<Parameter>()) {
    cluster_type = ClusterType::DATA;
  } else if (AnfUtils::IsRealKernel(node)) {
    auto result = supported_ffts_plus_kernel_type.find(AnfAlgo::GetKernelType(node));
    cluster_type = result == supported_ffts_plus_kernel_type.end() ? ClusterType::FFTS_PLUS_UNSUPPORTED
                                                                   : ClusterType::FFTS_PLUS_SUPPORTED;
  }
  MS_LOG(DEBUG) << "node: " << node->fullname_with_scope() << ", cluster type: " << cluster_type;
  return cluster_type;
}

bool GraphPartition::MergeSubGraph(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start MergeSubGraph, graph id: " << root_graph->graph_id();
  MergeAllNodes(root_graph);
  RemoveEndPld(root_graph);

#ifdef ENABLE_DUMP_IR
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
  if (save_graphs) {
    std::ostringstream oss;
    oss << "ffts_optimization/hwopt_d_ffts_after_graph_merge_" + std::to_string(root_graph->graph_id()) + ".ir";
    DumpIR(oss.str(), root_graph, true);
  }
#endif
  MS_LOG(INFO) << "End MergeSubGraph.";
  return true;
}

void GraphPartition::RemoveEndPld(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start RemoveEndPld: graph id: " << root_graph->graph_id();
  auto manager = root_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  for (const auto &end_pld_item : graph_info_.end_to_pld_) {
    auto end_node = end_pld_item.first;
    auto pld_node = end_pld_item.second;
    auto end_cnode = end_node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(end_cnode);
    auto end_input = end_cnode->input(kEndInputNodeIndex);
    auto pld_users = manager->node_users()[pld_node];
    if (pld_users.size() != 1) {
      MS_LOG(EXCEPTION) << "pld node's user size is not 1, user size is " << pld_users.size()
                        << ", node: " << pld_node->fullname_with_scope();
    }
    manager->SetEdge(end_node, kEndInputNodeIndex, NewValueNode(1));
    manager->SetEdge(pld_users.begin()->first, pld_users.begin()->second, end_input);
  }
  MS_LOG(INFO) << "End RemoveEndPld.";
}

void GraphPartition::MergeAllNodes(const KernelGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  MS_LOG(INFO) << "Start MergeAllNodes: graph id: " << root_graph->graph_id();
  for (const auto &sub_graph : graph_info_.sub_graphs_) {
    auto node_list = TopoSort(sub_graph->get_return());
    if (node_list.empty()) {
      MS_LOG(WARNING) << "graph's node list is empty, graph id:" << sub_graph->graph_id();
    }
    for (const auto &node : node_list) {
      if (!node->isa<CNode>()) {
        continue;
      }
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);

      // Nodes that have the attr of kAttrAdditionalNode do not belong to original graph, they are inserted in the
      // phase of partition graph. So they are not merged to original graph.
      if (common::AnfAlgo::HasNodeAttr(kAttrAdditionalNode, cnode) &&
          common::AnfAlgo::GetNodeAttr<bool>(cnode, kAttrAdditionalNode)) {
        continue;
      }

      // node belong to other graph, but used by the root graph, so need set origin graph to the node.
      if (graph_info_.node_to_origin_graph.find(cnode) == graph_info_.node_to_origin_graph.end()) {
        cnode->set_func_graph(root_graph);
        MS_LOG(INFO) << "node " << cnode->fullname_with_scope()
                     << " is a new node and set root_graph as the func graph.";
      } else {
        cnode->set_func_graph(graph_info_.node_to_origin_graph[cnode]);
      }
    }
  }
  MS_LOG(INFO) << "End MergeAllNodes.";
}

ClusterPtr GraphPartition::GetClusterByIndex(size_t index) const {
  if (graph_info_.clusters_.find(index) != graph_info_.clusters_.end()) {
    if (graph_info_.clusters_.at(index) == nullptr) {
      MS_LOG(EXCEPTION) << "Cluster " << index << " is null.";
    }
    return graph_info_.clusters_.at(index);
  }
  MS_LOG(EXCEPTION) << "Can not find cluster " << index;
}

ClusterPtr GraphPartition::GetClusterByNode(const AnfNodePtr &node) const {
  if (graph_info_.node_to_cluster_.find(node) != graph_info_.node_to_cluster_.end()) {
    if (graph_info_.node_to_cluster_.at(node) == nullptr) {
      MS_LOG(EXCEPTION) << "Node's cluster is null, node: " << node->fullname_with_scope()
                        << ", DebugString: " << node->DebugString();
    }
    return graph_info_.node_to_cluster_.at(node);
  } else {
    MS_LOG(EXCEPTION) << "Can not find node's cluster, node: " << node->fullname_with_scope()
                      << ", DebugString: " << node->DebugString();
  }
}

KernelGraphPtr GraphPartition::GetGraphByNode(const AnfNodePtr &node) const {
  if (graph_info_.node_to_subgraph_.find(node) != graph_info_.node_to_subgraph_.end()) {
    if (graph_info_.node_to_subgraph_.at(node) == nullptr) {
      MS_LOG(EXCEPTION) << " Node's func graph is null, node: " << node->fullname_with_scope()
                        << ", DebugString: " << node->DebugString();
    }
    return graph_info_.node_to_subgraph_.at(node);
  } else {
    MS_LOG(EXCEPTION) << "Can not find node's func graph, node: " << node->fullname_with_scope()
                      << ", DebugString: " << node->DebugString();
  }
}

void GraphPartition::DumpAllGraph(const KernelGraphPtr &root_graph) const {
  MS_EXCEPTION_IF_NULL(root_graph);
  for (const auto &graph : graph_info_.sub_graphs_) {
#ifdef ENABLE_DUMP_IR
    auto context_ptr = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context_ptr);
    bool save_graphs = context_ptr->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG);
    if (save_graphs) {
      std::ostringstream oss;
      oss << "ffts_optimization/hwopt_d_ffts_after_graph_partition_" + std::to_string(root_graph->graph_id()) + "_" +
               std::to_string(graph->graph_id()) + ".ir";
      DumpIR(oss.str(), graph, true);
    }
#endif
  }
}

std::string GraphPartition::DumpCluster(size_t cluster_index) const {
  auto cluster = GetClusterByIndex(cluster_index);
  return DumpCluster(cluster);
}

std::string GraphPartition::DumpCluster(const ClusterPtr &cluster) const {
  MS_EXCEPTION_IF_NULL(cluster);
  std::string print_info = "";
  print_info = "Cluster index: " + std::to_string(cluster->index_) +
               ", Cluster type:" + std::to_string(cluster->cluster_type_) + "\n\t node list:\n";
  print_info = std::accumulate(
    cluster->node_list_.begin(), cluster->node_list_.end(), print_info,
    [](string info, const AnfNodePtr &node) { return std::move(info) + "\t\t" + node->fullname_with_scope() + "\n"; });
  print_info += "\tinput cluster: ";
  for (auto in : cluster->in_cluster_) {
    print_info += std::to_string(in) + " ";
  }
  print_info += "\n\toutput cluster: ";
  for (auto out : cluster->out_cluster_) {
    print_info += std::to_string(out) + " ";
  }
  return print_info;
}

void GraphPartition::PrintAllCluster() const {
  for (const auto &cluster_graph : graph_info_.cluster_to_subgraph_) {
    MS_LOG(INFO) << "Cluster Info:\n" << DumpCluster(cluster_graph.first);
  }
}

void GraphPartition::ReplaceEndInput(const KernelGraphPtr &graph, const AnfNodePtr &new_input,
                                     const AnfNodePtr &old_input) const {
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto old_node_users = manager->node_users()[old_input];
  for (const auto &item : old_node_users) {
    if (IsPrimitiveCNode(item.first, std::make_shared<Primitive>(kEnd))) {
      manager->SetEdge(item.first, kEndInputNodeIndex, new_input);
    }
  }
}
}  // namespace mindspore::opt
