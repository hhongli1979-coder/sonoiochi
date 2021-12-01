/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "backend/optimizer/ascend/ir_fusion/softmax_grad_ext_fusion.h"
#include <memory>
#include "backend/session/anf_runtime_algorithm.h"
#include "ir/primitive.h"
#include "utils/utils.h"
#include "backend/optimizer/common/helper.h"

namespace mindspore {
namespace opt {
const BaseRef SoftmaxGradExtFusion::DefinePattern() const {
  VectorRef mul({prim::kPrimMul, input1_, input0_});
  VectorRef sum({sum_var_, mul});
  VectorRef sub({prim::kPrimSub, input0_, sum});
  VectorRef mul1({prim::kPrimMul, input2_, input1_});
  VectorRef mul_grad({prim::kPrimMul, mul1, sub});
  return mul_grad;
}

const BaseRef SoftmaxGradExtFusionV1::DefinePattern() const {
  VectorRef mul({prim::kPrimMul, input1_, input0_});
  VectorRef sum({sum_var_, mul});
  VectorRef sub({prim::kPrimSub, input0_, sum});
  VectorRef mul1({prim::kPrimMul, input1_, sub});
  VectorRef mul_grad({prim::kPrimMul, mul1, input2_});
  return mul_grad;
}

const BaseRef SoftmaxGradExtFusionV2::DefinePattern() const {
  VectorRef mul({prim::kPrimMul, input1_, input0_});
  VectorRef sum({sum_var_, mul});
  VectorRef sub({prim::kPrimSub, input0_, sum});
  VectorRef mul1({prim::kPrimMul, sub, input1_});
  VectorRef mul_grad({prim::kPrimMul, mul1, input2_});
  return mul_grad;
}

const BaseRef SoftmaxGradExtFusionV3::DefinePattern() const {
  VectorRef mul({prim::kPrimMul, input1_, input0_});
  VectorRef sum({sum_var_, mul});
  VectorRef sub({prim::kPrimSub, input0_, sum});
  VectorRef mul1({prim::kPrimMul, input1_, sub});
  VectorRef mul_grad({prim::kPrimMul, input2_, mul1});
  return mul_grad;
}

const BaseRef SoftmaxGradExtFusionV4::DefinePattern() const {
  VectorRef mul({prim::kPrimMul, input1_, input0_});
  VectorRef sum({sum_var_, mul});
  VectorRef sub({prim::kPrimSub, input0_, sum});
  VectorRef mul1({prim::kPrimMul, sub, input1_});
  VectorRef mul_grad({prim::kPrimMul, input2_, mul1});
  return mul_grad;
}

const AnfNodePtr SoftmaxGradExtFusion::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                               const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(equiv);
  MS_EXCEPTION_IF_NULL(node);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  if (kernel_graph == nullptr) {
    return nullptr;
  }
  auto manager = kernel_graph->manager();
  if (manager == nullptr) {
    return nullptr;
  }

  auto mul = GetAnfNodeByVar(equiv, mul_);
  auto mul1 = GetAnfNodeByVar(equiv, mul1_);
  auto sub = GetAnfNodeByVar(equiv, sub_);
  auto mul_grad = GetAnfNodeByVar(equiv, mul_grad_);
  if (mul == nullptr || mul1 == nullptr || sub == nullptr || mul_grad == nullptr) {
    MS_LOG(INFO) << "Base node is nullptr, can not do fusion, skip!";
    return nullptr;
  }

  auto c_mul = mul->cast<CNodePtr>();
  auto c_mul1 = mul1->cast<CNodePtr>();
  auto c_sub = sub->cast<CNodePtr>();
  auto c_mul_grad = mul_grad->cast<CNodePtr>();
  if (AnfAlgo::IsDynamicShape(c_mul) || AnfAlgo::IsDynamicShape(c_mul1) || AnfAlgo::IsDynamicShape(c_sub) ||
      AnfAlgo::IsDynamicShape(c_mul_grad)) {
    return nullptr;
  }
  for (size_t i = 0; i < 2; i++) {
    auto mul_input = AnfAlgo::VisitKernelWithReturnType(c_mul->input(i + 1), 0);
    auto sub_input = AnfAlgo::VisitKernelWithReturnType(c_sub->input(i + 1), 0);
    auto mul_grad_input = AnfAlgo::VisitKernelWithReturnType(c_mul_grad->input(i + 1), 0);
    if (mul_input.first == nullptr || sub_input.first == nullptr || mul_grad_input.first == nullptr) {
      MS_LOG(INFO) << "Base node input is nullptr, can not do fusion, skip! ";
      return nullptr;
    }
  }
  auto node_users = manager->node_users()[c_mul1];
  if (node_users.empty()) {
    MS_LOG(INFO) << "Node mul1 dont have a user, skip! " << c_mul1->fullname_with_scope();
    return nullptr;
  }
  size_t mul_input_id = 2;
  for (size_t i = 0; i < 2; i++) {
    for (size_t j = 0; j < 2; j++) {
      auto sub_input = AnfAlgo::VisitKernelWithReturnType(c_sub->input(i + 1), 0);
      auto mul_input = AnfAlgo::VisitKernelWithReturnType(c_mul->input(j + 1), 0);
      auto mul_input_node = mul_input.first;
      auto sub_input_node = sub_input.first;
      if (AnfAlgo::GetCNodeName(mul_input_node) == AnfAlgo::GetCNodeName(sub_input_node)) {
        mul_input_id = j;
        break;
      }
    }
    if (mul_input_id != 2) {
      break;
    }
  }
  if (!(mul_input_id == 0 || mul_input_id == 1)) {
    MS_LOG(INFO) << "SoftmaxGradExtFusion cannot be applied for different input!";
    return nullptr;
  }
  auto Softmax_input0 = c_mul->input(mul_input_id + 1);
  auto Softmax_input1 = c_mul->input(1 - mul_input_id + 1);

  size_t grad_input_id = 2;
  for (size_t i = 0; i < 2; i++) {
    auto c_mul_grad_input = AnfAlgo::VisitKernelWithReturnType(c_mul_grad->input(i + 1), 0);
    auto c_mul1_input = AnfAlgo::VisitKernelWithReturnType(c_mul1->input(0 + 1), 0);
    auto c_mul1_input_node = c_mul1_input.first;
    auto c_mul_grad_input_node = c_mul_grad_input.first;
    if (AnfAlgo::GetCNodeName(c_mul_grad_input_node) == AnfAlgo::GetCNodeName(c_mul1_input_node)) {
      grad_input_id = 1 - i;
      break;
    }

    if (grad_input_id != 2) {
      break;
    }
  }
  if (!(grad_input_id == 0 || grad_input_id == 1)) {
    MS_LOG(INFO) << "SoftmaxGradExtFusion cannot be applied for different input!";
    return nullptr;
  }
  auto Softmax_input2 = c_mul_grad->input(grad_input_id + 1);

//  auto input0 = GetAnfNodeByVar(equiv, input0_);
//  auto input1 = GetAnfNodeByVar(equiv, input1_);
//  auto input2 = GetAnfNodeByVar(equiv, input2_);
  auto sum = GetAnfNodeByVar(equiv, sum_var_);
  if (!GetBoolAttr(sum, kAttrKeepDims)) {
    MS_LOG(INFO) << "sum's attr keep_dims should be true if do fusion";
    return nullptr;
  }

  auto prim = std::make_shared<Primitive>(kSoftmaxGradExtOpName);
  auto fusion_node = NewCNode({NewValueNode(prim), Softmax_input0, Softmax_input1, Softmax_input2}, graph);
  MS_EXCEPTION_IF_NULL(fusion_node);
  fusion_node->set_scope(node->scope());
  fusion_node->set_abstract(node->abstract());
  AnfAlgo::CopyNodeAttr(kAttrKeepDims, "keepdims", sum, fusion_node);
  AnfAlgo::CopyNodeAttr(kAttrAxis, sum, fusion_node);
  return fusion_node;
}
}  // namespace opt
}  // namespace mindspore
