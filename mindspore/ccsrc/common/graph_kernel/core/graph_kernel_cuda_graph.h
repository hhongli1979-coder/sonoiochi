/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_GRAPH_KERNEL_CUAD_GRAPH_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_GRAPH_KERNEL_CUAD_GRAPH_H_

#include <vector>
#include <memory>
#include <map>
#include <sstream>
#include "kernel/akg/akg_kernel_build.h"
#include "ir/anf.h"
#include "backend/common/optimizer/optimizer.h"
#include "plugin/device/gpu/kernel/akg/akg_gpu_kernel_build.h"

namespace mindspore {
namespace graphkernel {
struct SubGraph {
  std::vector<AnfNodePtr> nodes_;
  std::vector<AnfNodePtr> inputs_;
  std::vector<AnfNodePtr> outputs_;
  SubGraph(const std::vector<AnfNodePtr> &nodes, const std::vector<AnfNodePtr> &inputs,
           const std::vector<AnfNodePtr> &outputs)
      : nodes_(nodes), inputs_(inputs), outputs_(outputs) {}
};

using SubGraphPtr = std::shared_ptr<SubGraph>;
class GraphKernelCudaGraph : public opt::Pass {
 public:
  GraphKernelCudaGraph() : Pass("graph_kernel_cuda_graph") {}
  ~GraphKernelCudaGraph() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 private:
  void MergeNodeInClondGraph(const FuncGraphPtr &func_graph, const std::vector<AnfNodePtr> &kernel_nodes);
  void SetCudaGraphKernelMod(const std::vector<AnfNodePtr> &kernel_nodes);
  void GetNodeListInputOuput(const std::vector<AnfNodePtr> &nodes, std::vector<AnfNodePtr> *inputs,
                             std::vector<AnfNodePtr> *outputs);
  void Init(const FuncGraphPtr &func_graph);

  std::vector<AnfNodePtr> nodes_;
  std::vector<std::vector<AnfNodePtr>> kernel_list_;
  std::vector<size_t> kernel_list_end_;
  std::vector<SubGraphPtr> sub_graph_list;
  std::shared_ptr<kernel::AkgGpuKernelBuilder> kernel_builder_;
  std::map<AnfNodePtr, int> input_cnode_;
  std::map<AnfNodePtr, int> output_cnode_;
};
}  // namespace graphkernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_GRAPH_KERNEL_CUAD_GRAPH_H_
