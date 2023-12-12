#ifndef MINDSPORE_LITE_TOOLS_GRAPH_KERNEL_CLUSTER_CCE_LIB_OPS_H_
#define MINDSPORE_LITE_TOOLS_GRAPH_KERNEL_CLUSTER_CCE_LIB_OPS_H_
#include "ir/func_graph.h"
#include "include/backend/optimizer/pass.h"
#include "backend/common/graph_kernel/core/graph_kernel_cluster.h"

namespace mindspore::graphkernel {
class ClusterCceLibOps : public GraphKernelCluster {
  /**
   * @brief This pass will cluster op in to subgraph and mark the cnode with "use_akg_cce" attr 
   *  in order to run akg cce lib.
   *  This pass will only cluster one node into one subgraph.
   *  This subgraph will not cluster new ops in  `graph_kernel_cluster_lite` pass.
   */
 public:
  ClusterCceLibOps() : GraphKernelCluster("cluster_cce_lib_ops") {}
  ~ClusterCceLibOps() override = default;
  std::vector<PrimitivePtr> GetClusterableOpList() override;
  bool IsClusterableOp(const AnfNodePtr &node) override;
  void CreateFuncGraph(const FuncGraphPtr &func_graph, const std::vector<size_t> &nodes_id) override;
};
} // namespace mindspore::graphkernel
#endif // MINDSPORE_LITE_TOOLS_GRAPH_KERNEL_CLUSTER_CCE_LIB_OPS_H_