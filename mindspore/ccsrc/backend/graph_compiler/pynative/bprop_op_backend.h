/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_OP_BACKEND_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_OP_BACKEND_H_

#include <string>
#include <memory>
#include <utility>
#include <map>
#include "backend/graph_compiler/backend_base.h"
#include "backend/graph_compiler/pynative/op_backend.h"
#include "backend/graph_compiler/pynative/bprop_graph_compiler.h"

namespace mindspore {
namespace compile {
class BACKEND_EXPORT BpropOpBackend : public MindRTBackendBase {
 public:
  BpropOpBackend(const std::string &backend_name, const std::string &device_name, uint32_t device_id)
      : MindRTBackendBase(backend_name, device_name, device_id),
        op_backend_(backend_name, device_name, device_id),
        op_dynamic_backend_(backend_name, device_name, device_id) {
    graph_compiler_ = std::make_shared<runtime::BpropGraphCompiler>();
  }

  // The parameter root_graph is a root graph, and the root graph maybe contain multiple sub graphs, It will traverse
  // all sub graphs to call CompileGraph.
  const ActorInfo &CompileGraphs(const FuncGraphPtr &func_graph) override;

  // Run Graph in the graph mode.
  void RunGraph(const ActorInfo &actor_info, const VectorRef &args, VectorRef *outputs) override;

  void CompileGraph(const FuncGraphPtr &func_graph, device::RunMode run_mode) override;

 private:
  // Compile the kernel graph which generated directly from front end(PyNative), and no need do graph partition.
  void CompileKernelGraph(const KernelGraphPtr &kernel_graph, const std::pair<AnfNodePtrList, AnfNodePtrList> &io_nodes,
                          DeviceContext *device_context, device::RunMode run_mode);
  // Split complete kernel graph to single op graph in PyNative back
  // propagation, then compile and run single op graph or pyboost op(if op registered).
  void RunGraphBySingleOp(const GraphCompilerInfo &graph_compiler_info, const VectorRef &args, VectorRef *outputs);

  void RunMsGradGraph(const CNodePtr &kernel, const VectorRef &args, VectorRef *outputs) const;

  // Cache output tensor ref count of kernels for back propagation graph in PyNative mode.
  std::map<GraphId, std::map<KernelWithIndex, size_t>> cnode_ref_counts_;

  OpBackend op_backend_;
  OpDynamicBackend op_dynamic_backend_;
};
}  // namespace compile
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_GRAPH_COMPILER_PYNATIVE_BPROP_OP_BACKEND_H_
