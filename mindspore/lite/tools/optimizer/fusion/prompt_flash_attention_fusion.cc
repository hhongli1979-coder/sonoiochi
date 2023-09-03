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
#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/prompt_flash_attention_fusion.h"
#include <memory>
#include <vector>
#include <unordered_map>
#include "nnacl/op_base.h"
#include "ops/op_utils.h"
#include "ops/batch_matmul.h"
#include "ops/fusion/flash_attention.h"
#include "ops/array_ops.h"
#include "ops/nn_ops.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "mindspore/core/ops/lite_ops.h"
#include "ops/prompt_flash_attention.h"

namespace mindspore::opt {
namespace {
constexpr auto kNamePromptFlashAttentionPatternForSD = "PromptFlashAttentionPatternForSD";
constexpr auto kNamePromptFlashAttentionPatternForPg = "PromptFlashAttentionPatternForPg";
constexpr auto kNamePromptFlashAttentionPatternForLLAMAPatternV1 = "PromptFlashAttentionPatternForLLAMAPatternV1";
constexpr auto kNamePromptFlashAttentionPatternForLLAMAPatternV2 = "PromptFlashAttentionPatternForLLAMAPatternV2";
constexpr size_t kNumIndex1 = 1;
constexpr size_t kNumIndex2 = 2;
constexpr size_t kNumIndex3 = 3;
constexpr size_t kNumDimSize4 = 4;

std::vector<int64_t> GetTensorShape(CNodePtr cnode, size_t input_index) {
  auto abstract = GetCNodeInputAbstract(cnode, input_index);
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "GetCNodeInputAbstract in promapt flash attention fusion.";
    return {};
  }
  std::vector<int64_t> shape = {};
  if (FetchShapeFromAbstract(abstract, &shape) != lite::RET_OK) {
    MS_LOG(ERROR) << "FetchShapeFromAbstract failed.";
    return {};
  }
  return shape;
}
}  // namespace

std::unordered_map<std::string, VectorRef> PromptFlashAttentionFusion::DefinePatterns() const {
  std::unordered_map<std::string, VectorRef> patterns;
  patterns[kNamePromptFlashAttentionPatternForSD] = DefineFlashAttentionPatternForSD();
  patterns[kNamePromptFlashAttentionPatternForPg] = DefineFlashAttentionPatternForPg();
  patterns[kNamePromptFlashAttentionPatternForLLAMAPatternV1] = DefineFlashAttentionPatternForLLAMAPatternV1();
  patterns[kNamePromptFlashAttentionPatternForLLAMAPatternV2] = DefineFlashAttentionPatternForLLAMAPatternV2();
  return patterns;
}

CNodePtr PromptFlashAttentionFusion::CreatePromptFlashAttentionCnodeForBNSD(
  const FuncGraphPtr &func_graph, const AnfNodePtr &node, const AnfNodePtr &q, const AnfNodePtr &k, const AnfNodePtr &v,
  const AnfNodePtr &atten_mask, int64_t num_heads, int64_t next_token, float scale_value) const {
  // create op
  auto prompt_flash_attention_prim = std::make_shared<ops::PromptFlashAttention>();
  if (prompt_flash_attention_prim == nullptr) {
    MS_LOG(ERROR) << "new prompt flash attention prim failed.";
    return nullptr;
  }
  // add attr
  prompt_flash_attention_prim->AddAttr("num_heads", api::MakeValue(num_heads));
  prompt_flash_attention_prim->AddAttr("input_layout", api::MakeValue("BNSD"));
  prompt_flash_attention_prim->AddAttr("next_tokens", api::MakeValue(next_token));
  prompt_flash_attention_prim->AddAttr("scale_value", api::MakeValue(scale_value));

  MS_LOG(ERROR) << "num heads: " << num_heads << ", input layout: BNSD, next tokens: " << next_token
                << ", scale value: " << scale_value;
  auto fa_prim_c = prompt_flash_attention_prim->GetPrim();
  if (fa_prim_c == nullptr) {
    MS_LOG(ERROR) << "fa_prim_c is nullptr.";
    return nullptr;
  }
  CNodePtr prompt_flash_attention_cnode = nullptr;
  if (atten_mask != nullptr) {
    prompt_flash_attention_cnode = func_graph->NewCNode(fa_prim_c, {q, k, v, atten_mask});
  } else {
    prompt_flash_attention_cnode = func_graph->NewCNode(fa_prim_c, {q, k, v});
  }
  if (prompt_flash_attention_cnode == nullptr) {
    MS_LOG(ERROR) << "new cnode failed.";
    return nullptr;
  }
  prompt_flash_attention_cnode->set_fullname_with_scope(node->fullname_with_scope() + "_prompt_flash_attention");
  if (node->abstract() != nullptr) {
    prompt_flash_attention_cnode->set_abstract(node->abstract()->Clone());
  }
  return prompt_flash_attention_cnode;
}

CNodePtr PromptFlashAttentionFusion::CreatePromptFlashAttentionNodeForSD(const std::string &pattern_name,
                                                                         const FuncGraphPtr &func_graph,
                                                                         const AnfNodePtr &node,
                                                                         const EquivPtr &equiv) const {
  auto matmul_2 = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_2 != nullptr, nullptr);
  auto cast_2 = matmul_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(cast_2 != nullptr, nullptr);
  auto softmax = cast_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(softmax != nullptr, nullptr);
  auto mul = softmax->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(mul != nullptr, nullptr);
  auto matmul_1 = mul->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_1 != nullptr, nullptr);
  auto transpose = matmul_1->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(transpose != nullptr, nullptr);
  auto q_reshape = matmul_1->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(q_reshape != nullptr, nullptr);
  auto k_reshape = transpose->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(k_reshape != nullptr, nullptr);
  auto v_reshape = matmul_2->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(v_reshape != nullptr, nullptr);
  // PromptFlashAttention input tensor
  auto q = q_reshape->input(kNumIndex1);
  MS_CHECK_TRUE_RET(q != nullptr, nullptr);
  auto k = k_reshape->input(kNumIndex1);
  MS_CHECK_TRUE_RET(k != nullptr, nullptr);
  auto v = v_reshape->input(kNumIndex1);
  MS_CHECK_TRUE_RET(v != nullptr, nullptr);

  auto input_tensor_q_shape = GetTensorShape(q_reshape, kNumIndex1);
  if (input_tensor_q_shape.size() != kNumDimSize4) {
    MS_LOG(WARNING) << "q shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_k_shape = GetTensorShape(k_reshape, kNumIndex1);
  if (input_tensor_k_shape.size() != kNumDimSize4) {
    MS_LOG(WARNING) << "k shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_v_shape = GetTensorShape(v_reshape, kNumIndex1);
  if (input_tensor_v_shape.size() != kNumDimSize4) {
    MS_LOG(WARNING) << "v shape is not 4 dims";
    return nullptr;
  }
  MS_LOG(WARNING) << "q name: " << q->fullname_with_scope() << " , k name: " << k->fullname_with_scope()
                  << " , v name: " << v->fullname_with_scope();
  MS_LOG(WARNING) << "q shape: " << input_tensor_q_shape << ", k shape: " << input_tensor_k_shape
                  << ", v shape: " << input_tensor_v_shape;

  // check input shape
  if (input_tensor_q_shape[kNumIndex3] <= 0 || input_tensor_q_shape[kNumIndex1] <= 0) {
    MS_LOG(ERROR) << "D is -1";
    return nullptr;
  }
  float scale_value = 1 / (pow(input_tensor_q_shape[kNumIndex3], 0.5));  // can not use auto, must use flot
  return CreatePromptFlashAttentionCnodeForBNSD(func_graph, node, q, k, v, nullptr, input_tensor_q_shape[kNumIndex1],
                                                input_tensor_q_shape[kNumIndex2], scale_value);
}

CNodePtr PromptFlashAttentionFusion::CreatePromptFlashAttentionNodeForPg(const std::string &pattern_name,
                                                                         const FuncGraphPtr &func_graph,
                                                                         const AnfNodePtr &node,
                                                                         const EquivPtr &equiv) const {
  auto matmul_2 = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_2 != nullptr, nullptr);
  //  auto v_transpose = matmul_2->input(2)->cast<CNodePtr>();
  //  auto v_reshape = v_transpose->input(1)->cast<CNodePtr>();
  auto cast_2 = matmul_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(cast_2 != nullptr, nullptr);
  auto softmax = cast_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(softmax != nullptr, nullptr);
  auto add = softmax->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(add != nullptr, nullptr);
  auto atten_mask_mul = add->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(atten_mask_mul != nullptr, nullptr);
  //  auto atten_mask_sub = atten_mask_mul->input(1)->cast<CNodePtr>();
  auto cast_1 = add->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(cast_1 != nullptr, nullptr);
  auto matmul_1 = cast_1->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_1 != nullptr, nullptr);
  auto div = matmul_1->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(div != nullptr, nullptr);
  //  auto q_transpose = div->input(1)->cast<CNodePtr>();
  //  MS_CHECK_TRUE_RET(q_transpose != nullptr, nullptr);
  //  auto q_reshape = q_transpose->input(1)->cast<CNodePtr>();
  //  auto k_transpose = matmul_1->input(2)->cast<CNodePtr>();
  //  auto k_reshape = q_transpose->input(1)->cast<CNodePtr>();

  // PromptFlashAttention input tensor
  auto q = div->input(kNumIndex1);
  MS_CHECK_TRUE_RET(q != nullptr, nullptr);
  auto k = matmul_1->input(kNumIndex2);
  MS_CHECK_TRUE_RET(k != nullptr, nullptr);
  auto v = matmul_2->input(kNumIndex2);
  MS_CHECK_TRUE_RET(v != nullptr, nullptr);
  auto atten_mask = atten_mask_mul->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(atten_mask != nullptr, nullptr);

  auto input_tensor_q_shape = GetTensorShape(div, kNumIndex1);
  if (input_tensor_q_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "q shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_k_shape = GetTensorShape(matmul_1, kNumIndex2);
  if (input_tensor_k_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "k shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_v_shape = GetTensorShape(matmul_2, kNumIndex2);
  if (input_tensor_v_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "v shape is not 4 dims";
    return nullptr;
  }
  MS_LOG(ERROR) << "q name: " << q->fullname_with_scope() << " , k name: " << k->fullname_with_scope()
                << " , v name: " << v->fullname_with_scope();
  MS_LOG(ERROR) << "q shape: " << input_tensor_q_shape << ", k shape: " << input_tensor_k_shape
                << ", v shape: " << input_tensor_v_shape;

  // check input shape
  if (input_tensor_q_shape[kNumIndex3] <= 0 || input_tensor_q_shape[kNumIndex1] <= 0) {
    MS_LOG(ERROR) << "D is -1";
    return nullptr;
  }
  float scale_value = 1 / (pow(input_tensor_q_shape[kNumIndex3], 0.5));
  return CreatePromptFlashAttentionCnodeForBNSD(func_graph, node, q, k, v, atten_mask, input_tensor_q_shape[kNumIndex1],
                                                0, scale_value);
}

CNodePtr PromptFlashAttentionFusion::CreatePromptFlashAttentionNodeForLLAMAPatternV1(const std::string &pattern_name,
                                                                                     const FuncGraphPtr &func_graph,
                                                                                     const AnfNodePtr &node,
                                                                                     const EquivPtr &equiv) const {
  auto matmul_2 = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_2 != nullptr, nullptr);
  auto cast_2 = matmul_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(cast_2 != nullptr, nullptr);
  auto softmax = cast_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(softmax != nullptr, nullptr);
  auto cast_1 = softmax->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(cast_1 != nullptr, nullptr);
  auto add = cast_1->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(add != nullptr, nullptr);

  auto attention_mask_mul = add->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(attention_mask_mul != nullptr, nullptr);
  // auto attention_mask_sub = attention_mask_mul->input(1)->cast<CNodePtr>();  // not use, but pattern shou add

  auto mul = add->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(mul != nullptr, nullptr);
  auto matmul_1 = mul->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_1 != nullptr, nullptr);
  // PromptFlashAttention input tensor
  auto q = matmul_1->input(kNumIndex1);
  MS_CHECK_TRUE_RET(q != nullptr, nullptr);
  auto k = matmul_1->input(kNumIndex2);
  MS_CHECK_TRUE_RET(k != nullptr, nullptr);
  auto v = matmul_2->input(kNumIndex2);
  MS_CHECK_TRUE_RET(v != nullptr, nullptr);
  auto atten_mask = attention_mask_mul->input(1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(atten_mask != nullptr, nullptr);

  auto input_tensor_q_shape = GetTensorShape(matmul_1, kNumIndex1);
  if (input_tensor_q_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "q shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_k_shape = GetTensorShape(matmul_1, kNumIndex2);
  if (input_tensor_k_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "k shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_v_shape = GetTensorShape(matmul_2, kNumIndex2);
  if (input_tensor_v_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "v shape is not 4 dims";
    return nullptr;
  }
  MS_LOG(ERROR) << "q name: " << q->fullname_with_scope() << " , k name: " << k->fullname_with_scope()
                << " , v name: " << v->fullname_with_scope();
  MS_LOG(ERROR) << "q shape: " << input_tensor_q_shape << ", k shape: " << input_tensor_k_shape
                << ", v shape: " << input_tensor_v_shape;
  // check input shape
  if (input_tensor_q_shape[kNumIndex3] <= 0 || input_tensor_q_shape[kNumIndex1] <= 0) {
    MS_LOG(ERROR) << "D is -1";
    return nullptr;
  }
  float scale_value = 1 / (pow(input_tensor_q_shape[kNumIndex3], 0.5));
  return CreatePromptFlashAttentionCnodeForBNSD(func_graph, node, q, k, v, atten_mask, input_tensor_q_shape[kNumIndex1],
                                                0, scale_value);
}

CNodePtr PromptFlashAttentionFusion::CreatePromptFlashAttentionNodeForLLAMAPatternV2(const std::string &pattern_name,
                                                                                     const FuncGraphPtr &func_graph,
                                                                                     const AnfNodePtr &node,
                                                                                     const EquivPtr &equiv) const {
  auto matmul_2 = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_2 != nullptr, nullptr);
  auto softmax = matmul_2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(softmax != nullptr, nullptr);
  auto add = softmax->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(add != nullptr, nullptr);

  auto attention_mask_mul = add->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(attention_mask_mul != nullptr, nullptr);
  // auto attention_mask_sub = attention_mask_mul->input(1)->cast<CNodePtr>();  // not use, but pattern shou add

  auto mul = add->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(mul != nullptr, nullptr);
  auto matmul_1 = mul->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul_1 != nullptr, nullptr);
  // PromptFlashAttention input tensor
  auto q = matmul_1->input(kNumIndex1);
  MS_CHECK_TRUE_RET(q != nullptr, nullptr);
  auto k = matmul_1->input(kNumIndex2);
  MS_CHECK_TRUE_RET(k != nullptr, nullptr);
  auto v = matmul_2->input(kNumIndex2);
  MS_CHECK_TRUE_RET(v != nullptr, nullptr);
  auto atten_mask = attention_mask_mul->input(1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(atten_mask != nullptr, nullptr);

  auto input_tensor_q_shape = GetTensorShape(matmul_1, kNumIndex1);
  if (input_tensor_q_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "q shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_k_shape = GetTensorShape(matmul_1, kNumIndex2);
  if (input_tensor_k_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "k shape is not 4 dims";
    return nullptr;
  }
  auto input_tensor_v_shape = GetTensorShape(matmul_2, kNumIndex2);
  if (input_tensor_v_shape.size() != kNumDimSize4) {
    MS_LOG(ERROR) << "v shape is not 4 dims";
    return nullptr;
  }
  MS_LOG(ERROR) << "q name: " << q->fullname_with_scope() << " , k name: " << k->fullname_with_scope()
                << " , v name: " << v->fullname_with_scope();
  MS_LOG(ERROR) << "q shape: " << input_tensor_q_shape << ", k shape: " << input_tensor_k_shape
                << ", v shape: " << input_tensor_v_shape;
  // check input shape
  if (input_tensor_q_shape[kNumIndex3] <= 0 || input_tensor_q_shape[kNumIndex1] <= 0) {
    MS_LOG(ERROR) << "D is -1";
    return nullptr;
  }
  float scale_value = 1 / (pow(input_tensor_q_shape[kNumIndex3], 0.5));
  return CreatePromptFlashAttentionCnodeForBNSD(func_graph, node, q, k, v, atten_mask, input_tensor_q_shape[kNumIndex1],
                                                0, scale_value);
}

AnfNodePtr PromptFlashAttentionFusion::Process(const std::string &patten_name, const FuncGraphPtr &func_graph,
                                               const AnfNodePtr &node, const EquivPtr &equiv) const {
  MS_LOG(ERROR) << "do fusion, pattern name: " << patten_name;
  if (func_graph == nullptr || node == nullptr || equiv == nullptr) {
    MS_LOG(ERROR) << "function graph, node or equiv is nullptr.";
    return nullptr;
  }
  if (!utils::isa<CNodePtr>(node)) {
    MS_LOG(ERROR) << "this node is not cnode, node name: " << node->fullname_with_scope();
    return nullptr;
  }
  if (IsMarkedTrainOp(utils::cast<CNodePtr>(node))) {
    MS_LOG(ERROR) << "node is train op, can not fusion.";
    return nullptr;
  }
  auto manager = Manage(func_graph);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return nullptr;
  }
  CNodePtr prompt_flash_attention_node = nullptr;
  if (patten_name == kNamePromptFlashAttentionPatternForSD) {
    prompt_flash_attention_node = CreatePromptFlashAttentionNodeForSD(patten_name, func_graph, node, equiv);
  } else if (patten_name == kNamePromptFlashAttentionPatternForPg) {
    prompt_flash_attention_node = CreatePromptFlashAttentionNodeForPg(patten_name, func_graph, node, equiv);
  } else if (patten_name == kNamePromptFlashAttentionPatternForLLAMAPatternV1) {
    prompt_flash_attention_node = CreatePromptFlashAttentionNodeForLLAMAPatternV1(patten_name, func_graph, node, equiv);
  } else if (patten_name == kNamePromptFlashAttentionPatternForLLAMAPatternV2) {
    prompt_flash_attention_node = CreatePromptFlashAttentionNodeForLLAMAPatternV2(patten_name, func_graph, node, equiv);
  } else {
    MS_LOG(ERROR) << " not patter.";
  }
  if (prompt_flash_attention_node == nullptr) {
    MS_LOG(INFO) << "flash attention op not fusion.";
    return nullptr;
  }
  manager->Replace(node, prompt_flash_attention_node);
  MS_LOG(ERROR) << "prompt flash attention node fusion success, node name: "
                << prompt_flash_attention_node->fullname_with_scope();
  return prompt_flash_attention_node;
}
}  // namespace mindspore::opt
