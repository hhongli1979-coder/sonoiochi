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
#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/ffn_cust_pass.h"
#include <memory>
#include <utility>
#include <string>
#include <climits>
#include "ops/op_utils.h"
#include "ops/array_ops.h"
#include "ops/nn_ops.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "mindspore/core/ops/lite_ops.h"
#include "ops/slice.h"
#include "ops/auto_generate/gen_lite_ops.h"
#include "ops/custom.h"
#include "tools/common/string_util.h"

namespace mindspore::opt {
namespace {
constexpr auto kNameFFNNameConf = "FFNCust";
constexpr auto kNameFFNPatternForSD = "FFNCustPatternForSD";
constexpr auto kNameFFNPatternForSDConst = "FFNCustPatternForSDConst";

constexpr size_t kNumIndex0 = 0;
constexpr size_t kNumIndex1 = 1;
constexpr size_t kNumIndex2 = 2;
constexpr size_t kNumIndex3 = 3;

}  // namespace

static std::vector<int64_t> GetTensorShape(const CNodePtr &cnode, size_t input_index) {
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

static std::vector<int64_t> GetTensorShapeParam(const AnfNodePtr &cnode) {
  auto parameter = cnode->cast<ParameterPtr>();
  auto abstract = parameter->abstract();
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

bool FFNCustPass::CheckInputShpae(const CNodePtr &input_x, const AnfNodePtr &weight1, const AnfNodePtr &weight2) const {
  if (op_attrs_map_.find(kNameFFNNameConf) != op_attrs_map_.end()) {
    auto input_shape = GetTensorShape(input_x, kNumIndex1);
    auto weight1_shape = GetTensorShapeParam(weight1);
    auto weight2_shape = GetTensorShapeParam(weight2);
    MS_LOG(INFO) << "input shape:" << input_shape << " weight1 shape:" << weight1_shape
                 << " weight2_shape:" << weight2_shape;
    if (input_shape.size() != kNumIndex3 || weight1_shape.size() != kNumIndex2 || weight2_shape.size() != kNumIndex2) {
      MS_LOG(WARNING) << "input shapes is not correct.";
      return false;
    }
    auto attr_map = op_attrs_map_.at("FFNCust");
    for (const auto &attr : attr_map) {
      auto shape_vec = mindspore::lite::SplitStringToVector(attr.second, ",");
      if (shape_vec.size() != kNumIndex2) {
        continue;
      }
      auto a = std::stoi(shape_vec[kNumIndex0]);
      auto b = std::stoi(shape_vec[kNumIndex1]);
      auto a_1 = INT_MAX;
      auto b_1 = INT_MAX;
      if (attr.first == "x_thresh") {
        a_1 = input_shape[kNumIndex1];
        b_1 = input_shape[kNumIndex2];
      }
      if (attr.first == "w1_thresh") {
        a_1 = weight1_shape[kNumIndex0];
        b_1 = weight1_shape[kNumIndex1];
      }
      if (attr.first == "w2_thresh") {
        a_1 = weight2_shape[kNumIndex0];
        b_1 = weight2_shape[kNumIndex1];
      }
      if (a > a_1 || b > b_1) {
        MS_LOG(WARNING) << attr.first << " shapes: [" << a_1 << " " << b_1 << "] is not match threshold [" << a << " "
                        << b << "].";
        return false;
      }
    }
  }
  return true;
}

std::unordered_map<std::string, VectorRef> FFNCustPass::DefinePatterns() const {
  MS_LOG(INFO) << "Start define FFN cust fusion patterns.";
  std::unordered_map<std::string, VectorRef> patterns;
  patterns[kNameFFNPatternForSD] = DefineFFNPatterbForSD();
  patterns[kNameFFNPatternForSDConst] = DefineFFNPatterbForSDConst();
  return patterns;
}

#define MAKE_VECTOR_REF_RIGHT(var_name, cond_name, cond_type, cur_ref, last_ref) \
  auto var_name = std::make_shared<Var>();                                       \
  MS_CHECK_TRUE_RET(var_name != nullptr, {});                                    \
  auto cond_name = std::make_shared<CondVar>(IsSpecifiedNode<&prim::cond_type>); \
  MS_CHECK_TRUE_RET(cond_name != nullptr, {});                                   \
  VectorRef cur_ref({cond_name, var_name, last_ref});

#define MAKE_VECTOR_REF_LEFT(var_name, cond_name, cond_type, cur_ref, last_ref)  \
  auto var_name = std::make_shared<Var>();                                       \
  MS_CHECK_TRUE_RET(var_name != nullptr, {});                                    \
  auto cond_name = std::make_shared<CondVar>(IsSpecifiedNode<&prim::cond_type>); \
  MS_CHECK_TRUE_RET(cond_name != nullptr, {});                                   \
  VectorRef cur_ref({cond_name, last_ref, var_name});

#define MAKE_VECTOR_REF_2(cond_name, cond_type, cur_ref, last_ref)               \
  auto cond_name = std::make_shared<CondVar>(IsSpecifiedNode<&prim::cond_type>); \
  MS_CHECK_TRUE_RET(cond_name != nullptr, {});                                   \
  VectorRef cur_ref({cond_name, last_ref});

#define MAKE_VECTOR_REF_3(cond_name, cond_type, cur_ref, last_ref1, last_ref2)   \
  auto cond_name = std::make_shared<CondVar>(IsSpecifiedNode<&prim::cond_type>); \
  MS_CHECK_TRUE_RET(cond_name != nullptr, {});                                   \
  VectorRef cur_ref({cond_name, last_ref1, last_ref2});

static bool CreateConVar(std::vector<CondVarPtr> &params) {
  for (size_t i = 0; i < params.size(); ++i) {
    params[i] = std::make_shared<CondVar>(IsParamNode);
    MS_CHECK_TRUE_RET(params[i] != nullptr, false
  }
  return true;
}

const VectorRef FFNCustPass::DefineFFNPatterbForSD() const {
  MS_LOG(INFO) << "Start define FFN cust fusion pattern for SD.";
  const size_t param_num = 8;
  std::vector<CondVarPtr> params(param_num);
  auto create_ret = CreateConVar(params);
  MS_CHECK_TRUE_RET(create_ret != true, {});

  size_t index = 0;
  auto input_x = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_x != nullptr, {});

  MAKE_VECTOR_REF_LEFT(matmul1, is_matmul1, kPrimMatMulFusion, matmul1_ref, input_x);
  MAKE_VECTOR_REF_RIGHT(add1, is_add1, kPrimAddFusion, add1_ref, matmul1_ref);
  MAKE_VECTOR_REF_2(is_shape, kPrimShape, shape_ref, add1_ref);

  auto gather = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(gather != nullptr, {});
  auto is_gather = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimGather>);
  MS_CHECK_TRUE_RET(is_gather != nullptr, {});
  VectorRef gather_ref({is_gather, shape_ref, gather, params[index++]});

  MAKE_VECTOR_REF_LEFT(add2, is_add2, kPrimAddFusion, add2_ref, gather_ref);
  MAKE_VECTOR_REF_LEFT(div1, is_div1, kPrimDivFusion, div1_ref, add2_ref);
  MAKE_VECTOR_REF_LEFT(mul1, is_mul1, kPrimMulFusion, mul1_ref, div1_ref);

  auto is_stridedslice1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimStridedSlice>);
  MS_CHECK_TRUE_RET(is_stridedslice1 != nullptr, {});
  VectorRef stridedslice1_ref(
    {is_stridedslice1, add1_ref, params[index++], mul1_ref, params[index++], params[index++]});

  MAKE_VECTOR_REF_LEFT(mul2, is_mul2, kPrimMulFusion, mul2_ref, div1_ref);

  auto is_stridedslice2 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimStridedSlice>);
  MS_CHECK_TRUE_RET(is_stridedslice2 != nullptr, {});
  VectorRef stridedslice2_ref({is_stridedslice2, add1_ref, mul1_ref, mul2_ref, params[index++], params[index++]});

  MAKE_VECTOR_REF_LEFT(div2, is_div2, kPrimDivFusion, div2_ref, stridedslice2_ref);
  MAKE_VECTOR_REF_2(is_erf, kPrimErf, erf_ref, div2_ref);
  MAKE_VECTOR_REF_LEFT(add3, is_add3, kPrimAddFusion, add3_ref, erf_ref);
  MAKE_VECTOR_REF_3(is_mul3, kPrimMulFusion, mul3_ref, stridedslice2_ref, add3_ref);
  MAKE_VECTOR_REF_LEFT(mul4, is_mul4, kPrimMulFusion, mul4_ref, mul3_ref);
  MAKE_VECTOR_REF_3(is_mul5, kPrimMulFusion, mul5_ref, stridedslice1_ref, mul4_ref);
  MAKE_VECTOR_REF_LEFT(matmul2, is_matmul2, kPrimMatMulFusion, matmul2_ref, mul5_ref);
  MAKE_VECTOR_REF_RIGHT(add4, is_add4, kPrimAddFusion, add4_ref, matmul2_ref);

  MS_LOG(INFO) << "finish define FFN fusion pattern for dynamic.";
  return add4_ref;
}

const VectorRef FFNCustPass::DefineFFNPatterbForSDConst() const {
  MS_LOG(INFO) << "Start define FFN cust fusion pattern for SD const.";
  const size_t param_num = 8;
  std::vector<CondVarPtr> params(param_num);
  auto create_ret = CreateConVar(params);
  MS_CHECK_TRUE_RET(create_ret != true, {});
  size_t index = 0;
  auto input_x = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(input_x != nullptr, {});

  MAKE_VECTOR_REF_2(is_shape, kPrimShape, shape_ref, add1_ref);

  MAKE_VECTOR_REF_LEFT(matmul1, is_matmul1, kPrimMatMulFusion, matmul1_ref, input_x);
  MAKE_VECTOR_REF_RIGHT(add1, is_add1, kPrimAddFusion, add1_ref, matmul1_ref);

  auto is_stridedslice1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimStridedSlice>);
  MS_CHECK_TRUE_RET(is_stridedslice1 != nullptr, {});
  VectorRef stridedslice1_ref(
    {is_stridedslice1, add1_ref, params[index++], params[index++], params[index++], params[index++]});

  auto is_stridedslice2 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimStridedSlice>);
  MS_CHECK_TRUE_RET(is_stridedslice2 != nullptr, {});
  VectorRef stridedslice2_ref(
    {is_stridedslice2, add1_ref, params[index++], params[index++], params[index++], params[index++]});

  MAKE_VECTOR_REF_LEFT(div2, is_div2, kPrimDivFusion, div2_ref, stridedslice2_ref);
  MAKE_VECTOR_REF_2(is_erf, kPrimErf, erf_ref, div2_ref);
  MAKE_VECTOR_REF_LEFT(add3, is_add3, kPrimAddFusion, add3_ref, erf_ref);
  MAKE_VECTOR_REF_3(is_mul3, kPrimMulFusion, mul3_ref, stridedslice2_ref, add3_ref);
  MAKE_VECTOR_REF_LEFT(mul4, is_mul4, kPrimMulFusion, mul4_ref, mul3_ref);
  MAKE_VECTOR_REF_3(is_mul5, kPrimMulFusion, mul5_ref, stridedslice1_ref, mul4_ref);
  MAKE_VECTOR_REF_LEFT(matmul2, is_matmul2, kPrimMatMulFusion, matmul2_ref, mul5_ref);
  MAKE_VECTOR_REF_RIGHT(add4, is_add4, kPrimAddFusion, add4_ref, matmul2_ref);

  MS_LOG(INFO) << "finish define FFN fusion pattern for const.";
  return add4_ref;
}

CNodePtr FFNCustPass::CreateFFNFusionNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                          const EquivPtr &equiv) const {
  MS_LOG(INFO) << "Start FFN cust fusion success.";
  MS_CHECK_TRUE_RET(node != nullptr, nullptr);
  auto cnode = node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(cnode != nullptr, nullptr);
  auto add4 = cnode;
  auto bias2 = add4->input(kNumIndex1);
  MS_CHECK_TRUE_RET(bias2 != nullptr, nullptr);

  auto matmul2 = add4->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul2 != nullptr, nullptr);

  auto weight2 = matmul2->input(kNumIndex2);
  MS_CHECK_TRUE_RET(weight2 != nullptr, nullptr);

  auto mul5 = matmul2->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(mul5 != nullptr, nullptr);
  auto slice1 = mul5->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(slice1 != nullptr, nullptr);
  auto add1 = slice1->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(add1 != nullptr, nullptr);

  auto bias1 = add1->input(kNumIndex1);
  MS_CHECK_TRUE_RET(bias1 != nullptr, nullptr);

  auto matmul1 = add1->input(kNumIndex2)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(matmul1 != nullptr, nullptr);
  auto input_x = matmul1->input(kNumIndex1)->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(input_x != nullptr, nullptr);
  auto weight1 = matmul1->input(kNumIndex2);
  MS_CHECK_TRUE_RET(weight1 != nullptr, nullptr);

  if (CheckInputShpae(input_x, weight1, weight2) != true) {
    return nullptr;
  }

  // create op
  auto ffn_fusion_prim = std::make_shared<ops::Custom>();
  MS_CHECK_TRUE_RET(ffn_fusion_prim != nullptr, nullptr);
  std::vector<std::string> input_names = {"x", "weight1", "weight2", "bias1", "bias2"};
  std::vector<std::string> output_names = {"y"};
  ffn_fusion_prim->set_type("FFN_PRO");
  ffn_fusion_prim->AddAttr("input_names", api::MakeValue(input_names));
  ffn_fusion_prim->AddAttr("output_names", api::MakeValue(output_names));
  ffn_fusion_prim->AddAttr("reg_op_name", api::MakeValue("FFN_PRO"));
  ffn_fusion_prim->AddAttr("activation", api::MakeValue("geglu"));
  ffn_fusion_prim->AddAttr("inner_precise", api::MakeValue(1));

  auto ffn_prim_c = ffn_fusion_prim->GetPrim();
  if (ffn_prim_c == nullptr) {
    MS_LOG(ERROR) << "ffn_prim_c is nullptr!";
    return nullptr;
  }
  auto ffn_cnode = func_graph->NewCNode(ffn_prim_c, {input_x, weight1, weight2, bias1, bias2});
  if (ffn_cnode == nullptr) {
    MS_LOG(ERROR) << "New FFN cnode failed!";
    return nullptr;
  }
  ffn_cnode->set_fullname_with_scope(node->fullname_with_scope() + "_ffn_cust_fusion");
  if (node->abstract() != nullptr) {
    ffn_cnode->set_abstract(node->abstract()->Clone());
  }

  auto manager = Manage(func_graph);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "Create Manage object failed!";
    return nullptr;
  }
  (void)manager->Replace(cnode, ffn_cnode);
  MS_LOG(INFO) << "Create FFN cust fusion success.";
  return ffn_cnode;
}

AnfNodePtr FFNCustPass::Process(const std::string &patten_name, const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                const EquivPtr &equiv) const {
  MS_LOG(INFO) << "Do FFN cust fusion, pattern name: " << patten_name << "   " << node->fullname_with_scope();
  if (func_graph == nullptr || node == nullptr || equiv == nullptr) {
    MS_LOG(ERROR) << "Function graph, node or equiv is nullptr!";
    return nullptr;
  }
  if (!utils::isa<CNodePtr>(node)) {
    MS_LOG(ERROR) << "This node is not cnode, node name: " << node->fullname_with_scope();
    return nullptr;
  }
  if (IsMarkedTrainOp(utils::cast<CNodePtr>(node))) {
    MS_LOG(ERROR) << "Node is train op, can not fusion!";
    return nullptr;
  }
  auto cnode = CreateFFNFusionNode(func_graph, node, equiv);
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "Create FFN cust fusion node is nullptr!";
    return nullptr;
  }
  MS_LOG(INFO) << "FFN cust node fusion success, fusion node name: " << cnode->fullname_with_scope();
  return cnode;
}

}  // namespace mindspore::opt
