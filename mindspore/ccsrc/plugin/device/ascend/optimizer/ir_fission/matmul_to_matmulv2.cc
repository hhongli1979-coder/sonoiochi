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
#include "plugin/device/ascend/optimizer/ir_fission/matmul_to_matmulv2.h"

#include <vector>
#include <memory>

#include "ops/framework_op_name.h"
#include "ops/array_ops.h"
#include "ops/math_op_name.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/utils.h"
#include "include/backend/optimizer/helper.h"
#include "utils/trace_base.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMatMulToMatMulV2InputSize = 4;
}  // namespace
const AnfNodePtr MatMulToMatMulV2::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = CheckAnfNodeIfCNodeAndInputSize(node, kMatMulToMatMulV2InputSize);
  auto num_zero = NewValueNode(std::make_shared<None>());
  auto matmulv2_inputs = std::vector<AnfNodePtr>{NewValueNode(std::make_shared<Primitive>(kMatMulOpName)),
                                                 cnode->input(kIndex1),
                                                 cnode->input(kIndex2),
                                                 num_zero,
                                                 cnode->input(kIndex3),
                                                 cnode->input(kIndex4)};
  auto matmulv2 = NewCNode(matmulv2_inputs, graph);
  matmulv2->set_scope(node->scope());
  matmulv2->set_abstract(cnode->abstract());
  return matmulv2;
}

const BaseRef MatMulToMatMulV2::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimMatMul, Xs});
}
}  // namespace opt
}  // namespace mindspore
