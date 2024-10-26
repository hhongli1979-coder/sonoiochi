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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_IR_FUSION_MATMUL_ASSIGNADD_FUSION_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_IR_FUSION_MATMUL_ASSIGNADD_FUSION_H_
#include <vector>
#include "include/backend/optimizer/optimizer.h"
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
class MatmulAssignAddFusion : public PatternProcessPass {
 public:
  explicit MatmulAssignAddFusion(bool multigraph = true) : PatternProcessPass("matmul_assignadd_fusion", multigraph) {}
  ~MatmulAssignAddFusion() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &, const EquivPtr &) const override;

 private:
  CNodePtr GetMatmul(const CNodePtr &assign_add) const;
  bool SupportFusion(const CNodePtr &assign_add, const CNodePtr &matmul, const FuncGraphManagerPtr &manager) const;
  AnfNodePtr CreateTranspose(const KernelGraphPtr &kernel_graph, const AnfNodePtr &assign_add,
                             const AnfNodePtr &matmul_input) const;
  AnfNodePtr CreateInplaceAddmm(const KernelGraphPtr &kernel_graph, const CNodePtr &assign_add,
                                const CNodePtr &matmul) const;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_IR_FUSION_MATMUL_ASSIGNADD_FUSION_H_
