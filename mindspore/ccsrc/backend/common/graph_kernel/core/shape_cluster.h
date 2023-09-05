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
#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_SHAPE_CLUSTER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_SHAPE_CLUSTER_H_
#include <vector>

#include "backend/common/graph_kernel/core/graph_kernel_cluster.h"

namespace mindspore::graphkernel {
class ShapeCluster : public GraphKernelCluster {
 public:
  ShapeCluster() : GraphKernelCluster("shape_cluster") {}
  ~ShapeCluster() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 protected:
  std::vector<PrimitivePtr> GetClusterableOpList() override;
  bool IsClusterableOp(const AnfNodePtr &node) override;

 private:
  void CreateFuncGraph(const FuncGraphPtr &func_graph, const std::vector<size_t> &nodes_id) override;
  std::vector<PrimitivePtr> GetShapeClusterOps();
  void PostProcess(const AnfNodePtr &node) const;
};

class ConvertCallToPrim : public opt::Pass {
 public:
  ConvertCallToPrim(const std::string &fg_name, const std::string &prim_name)
      : Pass("convert_call_to_prim"), fg_name_(fg_name), prim_name_(prim_name) {}
  ~ConvertCallToPrim() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 protected:
  std::string fg_name_;
  std::string prim_name_;
};

void ResetKernelInfo(const AnfNodePtrList &nodes);
}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_GRAPH_KERNEL_CORE_SHAPE_CLUSTER_H_
