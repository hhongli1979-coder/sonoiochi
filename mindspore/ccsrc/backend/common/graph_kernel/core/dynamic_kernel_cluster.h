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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_DYNAMIC_KERNEL_CLUSTER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_DYNAMIC_KERNEL_CLUSTER_H_
#include <vector>

#include "backend/common/graph_kernel/core/graph_kernel_cluster.h"

namespace mindspore::graphkernel {
class DynamicKernelCluster : public GraphKernelCluster {
 public:
  DynamicKernelCluster() : GraphKernelCluster("dynamic_kernel_cluster") {}
  ~DynamicKernelCluster() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 protected:
  std::vector<PrimitivePtr> GetClusterableOpList();
  bool IsClusterableOp(const AnfNodePtr &node) override;
};

}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_DYNAMIC_KERNEL_CLUSTER_H_
