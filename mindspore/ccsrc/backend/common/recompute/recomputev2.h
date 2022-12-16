#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTEV2_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTEV2_H_

#include "ir/func_graph.h"
#include "ir/anf.h"
#include "mindspore/core/ops/core_ops.h"
#include "include/common/utils/utils.h"
#include "include/common//utils/anfalgo.h"
#include "mindspore/ccsrc/backend/common/session/kernel_graph.h"
#include "recompute_node.h"
#include "recompute_param.h"

#include <vector>
#include <set>
#include <string>
#include <iostream>

#define MAX_GRAPH_SIZE 50000

namespace mindspore {
namespace auto_recompute {
class RecomputeV2 {
 public:
  typedef std::bitset<MAX_GRAPH_SIZE> Subgraph;

 private:
  // helper function to filter nodes
  ValuePtr GetRecomputeCNodeAttr(const AnfNodePtr &node);
  bool IsBpropNode(const AnfNodePtr &node);

  void GetAvaliableMemory(const KernelGraphPtr &kernel_graph);

  void InitBasicInfo(const session::KernelGraph *graph);
  void InitARNode(const session::KernelGraph *graph);
  void InitARTensor(const session::KernelGraph *graph);
  void InitARInputTensor(const session::KernelGraph *graph);
  void InitCommonNodeInputs(bool is_all_nop_node, const CNodePtr &kernel);
  void InitAtomicCleanInputs(bool enable_fusion_clear, const CNodePtr &kernel);
  void InitNodeDependency();

  ARParamPtr GetARParam(const AnfNodePtr &node, size_t index);
  ARParamPtr CreateARParam(const AnfNodePtr &node, size_t index);

  // Functions for matching algorithm
  void MatchGraph();

  // Functions for solving dp problem
  void MarkNotRecomputeNode();
  size_t GetPartitionMemory(const Subgraph &subgraph);
  size_t GetPartitionMemoryForGrad(const Subgraph &subgraph);
  double GetPartitionRuntimeCost(const Subgraph &subgraph);
  Subgraph GetLowerSet(const Subgraph &subgraph);
  Subgraph GetUpperSet(const Subgraph &subgraph);
  Subgraph GetUpperSetBW(const Subgraph &subgraph);
  // void ComputeRequiredStatistics();
  bool SolveDPV2();
  bool SolveDPV3();
  void GetM2M3M4();
  void GetRecomputeTimeAndMemForVj(size_t i, size_t j, Subgraph &vi, Subgraph &vj);
  size_t GetM2M3M4ForVj(size_t i, size_t j, Subgraph &vi, Subgraph &vj);
  void EvalPartionMem();
  size_t GetMemoryForPartition(size_t i, size_t j, Subgraph vi, Subgraph vj);
  void MarkRecomputeNode();

  // Functions for creating recomputing op
  bool IsSetRecomputeCNodeAttr(const AnfNodePtr &node);
  bool IsCandidateRecomputedNode(const CNodePtr &node);
  void InsertRecomputedNodes(const KernelGraphPtr &kernel_graph);
  std::vector<CNodePtr> FindCandidateRecomputedNodes(const FuncGraphManagerPtr &mng,
                                                     const std::vector<CNodePtr> &cnodes);
  void GetMaxSubGraph(const FuncGraphManagerPtr &mng, mindspore::HashSet<CNodePtr> *recomputed_nodes, bool get_inputs,
                      bool get_outputs);
  void SetRecomputedAttr(const FuncGraphManagerPtr &mng);
  bool SetDependencyRecomputedAttr(const CNodePtr &node);
  void GetTupleGetItemOutputNodes(const FuncGraphManagerPtr &mng, const AnfNodePtr &node,
                                  std::vector<AnfNodePtr> *tuple_getitem_output_nodes);
  void GetOriginRecomputeAndTargetNodes(const FuncGraphManagerPtr &mng,
                                        const mindspore::HashSet<CNodePtr> &max_recomputed_sub_graph,
                                        mindspore::HashSet<CNodePtr> *recompute_nodes,
                                        mindspore::HashSet<CNodePtr> *target_nodes);
  std::vector<AnfNodePtr> GetFirstTargetInputs(const std::vector<CNodePtr> &origin_nodes_topological,
                                               const mindspore::HashSet<CNodePtr> &recomputed_origin_nodes,
                                               const mindspore::HashSet<CNodePtr> &target_nodes);
  void DuplicateRecomputedNodes(const FuncGraphPtr &graph, const mindspore::HashSet<CNodePtr> &target_nodes,
                                const mindspore::HashSet<CNodePtr> &origin_recomputed_nodes,
                                const std::vector<AnfNodePtr> &first_target_inputs,
                                mindspore::HashMap<CNodePtr, CNodePtr> *origin_to_recomputed_nodes);
  CNodePtr NewRecomputedNode(const FuncGraphPtr &graph, const CNodePtr &origin_node,
                             const std::vector<AnfNodePtr> &first_target_inputs,
                             const mindspore::HashSet<CNodePtr> &recomputed_origin_nodes,
                             mindspore::HashMap<CNodePtr, CNodePtr> *origin_to_recomputed_nodes);
  CNodePtr CreateNewRecomputedNode(const FuncGraphPtr &graph, const CNodePtr &origin_node,
                                   const std::vector<AnfNodePtr> &new_inputs);

 public:
  //  recompute() = default;
  //  ~recompute() = default;
  bool Run(const KernelGraphPtr &kernel_graph);

 private:
  size_t memory_budget_ = 0;
  size_t graph_size_ = 0;

  size_t group_size_ = 1;

  std::vector<ARNodePtr> cnode_list_;
  std::vector<ARTensorPtr> tensor_list_;
  std::vector<ARParamPtr> parameter_list_;

  mindspore::HashMap<void *, std::vector<ARNodePtr>> nodes_map_;
  mindspore::HashMap<void *, std::vector<ARParamPtr>> parameters_map_;
  mindspore::HashMap<size_t, ARTensorPtr> tensors_map_;

  mindspore::HashMap<CNodePtr, uint32_t> cnode_to_id_;

  std::vector<Subgraph> graph_partitions_;
  std::vector<Subgraph> lower_set_;
  std::vector<Subgraph> upper_set_;
  size_t num_forward_;
  std::vector<size_t> partition_memory_;
  std::vector<std::vector<size_t>> mem234_;
  std::vector<std::vector<size_t>> cache_mem_;
  std::vector<std::vector<size_t>> recompute_time_;
  Subgraph final_partition_;

  std::unordered_map<Subgraph, int> partition_id_;

  // auxiliary variables for dp algorithm
  std::vector<std::vector<size_t>> dp_to_;
  std::vector<std::vector<double>> dp_time_;
  std::vector<std::vector<size_t>> dp_memory_;
  std::vector<std::vector<size_t>> peak_;

  // store the recompute solution path
  std::vector<size_t> solution;

  // store the matching results
  std::vector<std::set<size_t>> match_res;
};
}  // namespace auto_recompute
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_RECOMPUTEV2_H_
