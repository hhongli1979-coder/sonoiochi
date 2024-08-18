/**
 * Copyright 2021-2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_ADAPTER_GRAPH_KERNEL_OPTIMIZATION_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_ADAPTER_GRAPH_KERNEL_OPTIMIZATION_H_

#include <functional>
#include <vector>
#include "include/backend/kernel_graph.h"
#include "include/backend/optimizer/optimizer.h"
#include "include/backend/optimizer/pass_manager.h"
#include "backend/common/graph_kernel/graph_kernel_flags.h"

namespace mindspore::graphkernel {
using opt::PassManagerPtr;
class GraphKernelOptimizer {
 public:
  void Init(const KernelGraphPtr &kernel_graph);
  void RunPhase1(const KernelGraphPtr &kernel_graph);
  void RunPhase2(const KernelGraphPtr &kernel_graph);

  void RunKernelPacket(const KernelGraphPtr &kernel_graph);

 private:
  void Phase2Init() const;
  // Fusion pass
  PassManagerPtr FusionProcess() const;
  // Pre-process
  PassManagerPtr PreProcess() const;
  // Cluster kernels
  PassManagerPtr Cluster() const;
  // High level optimize 1
  PassManagerPtr HighLevelOpt1() const;
  // Split kernels
  PassManagerPtr Split() const;
  // High level optimize 2
  PassManagerPtr HighLevelOpt2() const;
  // Combine kernels
  PassManagerPtr Combine() const;
  // Build kernels
  PassManagerPtr Build() const;
  // Post-process
  PassManagerPtr PostProcess() const;
  // Pack a device op with input host ops
  PassManagerPtr KernelPacket() const;

  bool is_gpu{false};
  bool is_ascend{false};
  bool is_cpu{false};
  bool is_ge{false};
  bool is_dvm{false};
};

BACKEND_EXPORT void GraphKernelOptimize(const KernelGraphPtr &kernel_graph,
                                        const std::function<bool(const GraphKernelFlags &)> &check_func = nullptr,
                                        const std::function<void()> &other_func = nullptr);
BACKEND_EXPORT bool GraphKernelSupported(const std::vector<AnfNodePtr> &nodes);
BACKEND_EXPORT void KernelPacketOptimize(const KernelGraphPtr &kernel_graph);
}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_ADAPTER_GRAPH_KERNEL_OPTIMIZATION_H_
