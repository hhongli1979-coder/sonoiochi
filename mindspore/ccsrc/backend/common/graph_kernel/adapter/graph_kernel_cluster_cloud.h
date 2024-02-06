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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_ADAPTER_GRAPH_KERNEL_CLUSTER_CLOUD_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_ADAPTER_GRAPH_KERNEL_CLUSTER_CLOUD_H_
#include <vector>
#include <unordered_set>
#include <string>
#include "backend/common/graph_kernel/core/graph_kernel_cluster.h"

namespace mindspore::graphkernel {
class StaticShapeCluster : public GraphKernelCluster {
 public:
  StaticShapeCluster();
  ~StaticShapeCluster() override = default;

 protected:
  uint64_t GetFlag(const AnfNodePtr &node) const;
  bool IsClusterableOp(const AnfNodePtr &node) override;

  std::unordered_set<std::string> enable_cluster_ops_only_;
  std::unordered_set<std::string> enable_cluster_ops_;
  std::unordered_set<std::string> disable_cluster_ops_;
};

class DynamicShapeCluster : public GraphKernelCluster {
 public:
  DynamicShapeCluster() : GraphKernelCluster("graph_kernel_cluster_for_dynshape") {}
  ~DynamicShapeCluster() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 protected:
  std::vector<PrimitivePtr> GetClusterableOpList();
  bool IsClusterableOp(const AnfNodePtr &node) override;
};
}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_ADAPTER_GRAPH_KERNEL_CLUSTER_CLOUD_H_
