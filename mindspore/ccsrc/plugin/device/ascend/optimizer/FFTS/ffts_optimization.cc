

#include "plugin/device/ascend/optimizer/FFTS/ffts_optimization.h"

#include "plugin/device/ascend/optimizer/FFTS/graph_partition.h"

namespace mindspore {
namespace opt {
bool FFTSOptimization::RunPass(const FuncGraphPtr &graph) {
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  // TODO debug
  //  if (kernel_graph->graph_id() == 0) {
  //    return true;
  //  }
  auto partitioner = GraphPartition::GetInstance();
  partitioner.Partition(kernel_graph);
  partitioner.MergeSubGraph(kernel_graph);
  MS_LOG(EXCEPTION) << "No need process.";
  //  for (auto sub_graph : partitioner.GetSubGraph(graph)) {
  //    // TODO ffts optimization
  //    // FFTSOptimization(sub_graph);
  //  }
  //  partitioner.Merge(kernel_graph);
  return true;
}
}  // namespace opt
}  // namespace mindspore