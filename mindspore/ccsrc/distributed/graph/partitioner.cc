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
#include <memory>
#include "include/common/utils/parallel_context.h"
#if defined(__linux__) && defined(WITH_BACKEND)
#include "include/backend/distributed/ps/ps_context.h"
#include "include/backend/distributed/cluster/cluster_context.h"
#else
#include "include/backend/distributed/cluster/dummy_cluster_context.h"
#endif
#include "include/backend/distributed/collective/collective_manager.h"
#include "include/backend/distributed/graph/partitioner.h"
#include "include/backend/distributed/mode/mpmd_mode.h"

namespace mindspore {
namespace distributed {
DistributedGraphPartitioner::DistributedGraphPartitioner(const FuncGraphPtr &root)
    : root_(root), fgs_(root->manager()->func_graphs()), exec_mode_(nullptr) {}

DistributedGraphPartitioner::~DistributedGraphPartitioner() {
  root_ = nullptr;
  fgs_ = {};
  exec_mode_ = nullptr;
  labels_ = {};
}

void DistributedGraphPartitioner::Run() {
  // Create distributed execution mode object.
  GenerateExecMode();
  if (exec_mode_ == nullptr) {
    MS_LOG(EXCEPTION) << "Only MPMD mode is supported for now, please check if auto-parallel is enabled.";
  }

  // Dye DAG with distributed labels.
  labels_ = exec_mode_->Dye();

  // Prebuild distributed DAG before it gets partitioned.
  exec_mode_->PreBuildDistributedGraph();

  // Create inter-process edges for given distributed labels.
  InterProcessEdgePtrList comm_edges = exec_mode_->GenerateInterProcessEdges(labels_);

  // Do communication edge fusion.
  exec_mode_->DoCommOpFusion(comm_edges);

  // Do partition.
  DoGraphPartition(comm_edges);

  // Postbuild DAG after distributed graph partition.
  exec_mode_->PostBuildDistributedGraph();
}

void DistributedGraphPartitioner::GenerateExecMode() {
  // Get distributed meta data of this process and generate its label.
  uint32_t rank_id = collective::CollectiveManager::instance()->global_rank_id();
  std::string role = cluster::ClusterContext::instance()->node_role();
  this_proc_label_ = std::make_shared<RankLabel>(rank_id, role);
  MS_EXCEPTION_IF_NULL(this_proc_label_);

  bool enable_ps = false;
  bool enable_embedding_cache = false;
#if defined(__linux__) && defined(WITH_BACKEND)
  enable_ps = ps::PSContext::instance()->is_ps_mode();
  enable_embedding_cache = ps::PSContext::instance()->cache_enable();
#endif
  std::string parallel_mode = parallel::ParallelContext::GetInstance()->parallel_mode();
  MS_LOG(INFO) << "Current parallel mode is " << parallel_mode;
  bool using_parallel = (parallel_mode != parallel::kStandalone) ? true : false;

  // The conditions' priority is: EmbeddingCache > Parameter Server > General.
  if (enable_embedding_cache) {
    mode_enum_ = distributed::DistExecutionMode::kEmbeddingCacheMode;
  } else if (enable_ps) {
    mode_enum_ = distributed::DistExecutionMode::kPSMode;
  } else if (using_parallel) {
    mode_enum_ = distributed::DistExecutionMode::kParallelMode;
    exec_mode_ = std::make_shared<MPMDMode>(root_, rank_id, role);
  } else {
    mode_enum_ = distributed::DistExecutionMode::kGeneralMode;
  }
  MS_LOG(INFO) << "Generated distributed strategy is " << mode_enum_;
}

void DistributedGraphPartitioner::DoGraphPartition(const InterProcessEdgePtrList &edges) {
  // Step 1: Add dependency between edges on this process.
  AddDependencyBetweenEdges(edges);
  // Step 2: Replace inputs with communication ops in inter-process edges.
  EliminateExtraNodes(edges);
}

void DistributedGraphPartitioner::AddDependencyBetweenEdges(const InterProcessEdgePtrList &edges) {
  MS_LOG(INFO) << "Start adding dependency between edges.";
  // Edges that send data to other processes are considered as out-degrees of this process.
  // Edges that receive data from other processes are considered as in-degrees of this process.
  InterProcessEdgePtrList in_degree_edges;
  InterProcessEdgePtrList out_degree_edges;
  // Hanging src nodes to its communication operators.
  AnfNodePtrMatrix hanging_src_nodes;
  for (const InterProcessEdgePtr &e : edges) {
    MS_EXCEPTION_IF_NULL(e);
    const SrcNodeInfo &src_node_info = e->GetSrcNodeInfo();
    const DstNodeInfo &dst_node_info = e->GetDstNodeInfo();
    // If this process is src, this edge is out-degree, and the src communication op could be hanging.
    // So we need to filter out these nodes and add dependency to latest user nodes.
    if (src_node_info.src_label->WeakEqual(this_proc_label_)) {
      MS_LOG(INFO) << "Out-degree edge: " << e->ToString()
                   << "'s src communication nodes could be hanging. Need to add dependency.";
      AnfNodePtrList src_comm_ops = e->SrcCommOps();
      // Store mapping of src node and its output communication ops.
      (void)std::for_each(src_comm_ops.begin(), src_comm_ops.end(),
                          [&hanging_src_nodes, &src_node_info](const auto &n) {
                            (void)hanging_src_nodes[src_node_info.src_node].insert(n);
                            MS_LOG(INFO) << "Src communication node: " << n->fullname_with_scope() << " is hanging.";
                          });
      out_degree_edges.push_back(e);
    }
    if (dst_node_info.dst_label->WeakEqual(this_proc_label_)) {
      in_degree_edges.push_back(e);
    }
  }

  // This step is vital. It builds a map consists of all dependencies to src nodes, which helps to add explicit
  // dependency edges for hanging nodes.
  AnfNodePtrMatrix user_nodes_to_hang_nodes = FilterDependencyToHangNodes(fgs_, hanging_src_nodes);

  // Depend hanging nodes(src communication ops) to latest user nodes(dst communciation ops).
  AnfNodePtrMatrix still_hanging_nodes =
    DependHangingNodes(hanging_src_nodes, in_degree_edges, user_nodes_to_hang_nodes);
  for (const auto &p : still_hanging_nodes) {
    MS_LOG(INFO) << "After depending procedure, node: " << p.first->fullname_with_scope() << " is still hanging.";
  }

  // Add dependency for hanging nodes that can't connect to in-degree edges.
  HandleStillHangingNodes(still_hanging_nodes);

  MS_LOG(INFO) << "End adding dependency between edges.";
}

void DistributedGraphPartitioner::EliminateExtraNodes(const InterProcessEdgePtrList &edges) {
  MS_LOG(INFO) << "Start eliminating nodes not on this process.";
  for (const InterProcessEdgePtr &e : edges) {
    MS_EXCEPTION_IF_NULL(e);
    // After this step, the src nodes on other processes will be replaced by other ops like Recv, etc.
    e->SplitEdge(this_proc_label_);
  }
  MS_LOG(INFO) << "End eliminating nodes not on this process.";
}

AnfNodePtrMatrix DistributedGraphPartitioner::DependHangingNodes(const AnfNodePtrMatrix &hanging_src_nodes,
                                                                 const InterProcessEdgePtrList &in_degree_edges,
                                                                 const AnfNodePtrMatrix &user_nodes_to_hang_nodes) {
  // A map for nodes that are still hanging after creating dependency procedure.
  // We need to connect these nodes to the output.
  AnfNodePtrMatrix still_hanging_nodes = hanging_src_nodes;

  // Traverse all in-degree edges' user nodes and get their depended hanging nodes.
  for (const InterProcessEdgePtr &e : in_degree_edges) {
    MS_EXCEPTION_IF_NULL(e);
    AnfNodePtr dst_node = e->GetDstNodeInfo().dst_node;
    MS_EXCEPTION_IF_NULL(dst_node);
    if (user_nodes_to_hang_nodes.count(dst_node) == 0) {
      MS_LOG(DEBUG) << "In-degree edge " << e->ToString() << " user node " << dst_node->fullname_with_scope()
                    << " has no dependency to hanging nodes.";
      continue;
    }
    AnfNodePtrSet depended_hanging_nodes = user_nodes_to_hang_nodes.at(dst_node);
    // Not every nodes in depend_hanging_nodes is needed for dst_node because they could have dependency to each other
    // as well. So we need to reduce this set to minimum dependency.
    AnfNodePtrSet min_depend_hanging_nodes = ReduceToMinDependNodeSet(depended_hanging_nodes, hanging_src_nodes);
    for (const AnfNodePtr &n : min_depend_hanging_nodes) {
      MS_LOG(INFO) << "For in-degree edge's dst_node: " << dst_node->fullname_with_scope()
                   << ", it minimally depends on node: " << n->fullname_with_scope();
    }

    // Find the src communication ops and connect then to dst communication ops.
    std::for_each(min_depend_hanging_nodes.begin(), min_depend_hanging_nodes.end(),
                  [&](const AnfNodePtr &depended_node) {
                    if (hanging_src_nodes.count(depended_node) != 0) {
                      Depend(hanging_src_nodes.at(depended_node), e->DstCommOps());
                      // Erase depended node after it's not hanging.
                      (void)still_hanging_nodes.erase(depended_node);
                    }
                  });
  }
  return still_hanging_nodes;
}

void DistributedGraphPartitioner::HandleStillHangingNodes(const AnfNodePtrMatrix &still_hanging_nodes) {
  // There may be multiple fgs, process hanging nodes in each graph respectively.
  // This is a map stores the relationship between fgs and hanging communication ops.
  std::map<FuncGraphPtr, AnfNodePtrList> fg_to_hanging_nodes;
  (void)std::for_each(still_hanging_nodes.begin(), still_hanging_nodes.end(), [&fg_to_hanging_nodes](const auto &p) {
    auto &hanging_nodes = fg_to_hanging_nodes[p.first->func_graph()];
    hanging_nodes.insert(hanging_nodes.end(), p.second.begin(), p.second.end());
  });

  for (const auto &p : fg_to_hanging_nodes) {
    const FuncGraphPtr &fg = p.first;
    MS_EXCEPTION_IF_NULL(fg);
    const AnfNodePtrList &hanging_nodes = p.second;

    // Just collect all hanging nodes and make tuple, then connect to output.
    AnfNodePtr make_tuple_node = CreateMakeTupleNode(fg, hanging_nodes);
    MS_EXCEPTION_IF_NULL(make_tuple_node);
    const auto &origin_output = fg->output();
    MS_EXCEPTION_IF_NULL(origin_output);

    if (labels_.n_labels_.count(origin_output) == 0) {
      MS_LOG(EXCEPTION) << "The origin output node: " << origin_output->fullname_with_scope()
                        << " of graph: " << fg->ToString()
                        << " does not have corresponding distributed label. Please check graph ir.";
    }

    // This step is vital: if output of this graph is not on this process, must create a dummy output to replace the
    // original one. This also means this process must still have hanging nodes.
    AnfNodePtr replaced_output;
    if (labels_.n_labels_.at(origin_output)->WeakEqual(this_proc_label_)) {
      replaced_output = origin_output;
    } else {
      replaced_output = CreateReplacedNode(fg, origin_output);
    }
    MS_EXCEPTION_IF_NULL(replaced_output);

    // Create depend node for make_tuple_node and replaced_output.
    AnfNodePtr final_depend_node = CreateDependNode(fg, replaced_output, make_tuple_node);
    MS_EXCEPTION_IF_NULL(final_depend_node);
    fg->manager()->SetEdge(fg->get_return(), kIndex1, final_depend_node);
  }
}
}  // namespace distributed
}  // namespace mindspore
