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
#include "tools/optimizer/fusion/groupnorm_transpose_bmm_fusion_nd.h"
#include <memory>
#include <utility>
#include "ops/op_utils.h"
#include "ops/array_ops.h"
#include "ops/nn_ops.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "mindspore/core/ops/lite_ops.h"
#include "ops/slice.h"
#include "ops/auto_generate/gen_lite_ops.h"
#include "ops/custom.h"

namespace mindspore::opt {

namespace {

constexpr auto kNameGNBMMPatternForSDXL = "GNBMMPatternForSDXL";

constexpr size_t kNumIndex0 = 0;
constexpr size_t kNumIndex1 = 1;
constexpr size_t kNumIndex2 = 2;
constexpr size_t kNumIndex3 = 3;
constexpr size_t kNumDimSize4 = 4;
constexpr size_t kNumShapeSize4 = 4;
constexpr int kNumMultiple32 = 32;
constexpr int kNumMultiple16 = 16;
constexpr int64_t kNumDValue = 40;
constexpr int kNumPowerTwo = 2;
constexpr float kNumPowerHalf = 0.5;
constexpr float kNumEps = 0.00001;

std::vector<int64_t> GetTensorShape(CNodePtr cnode, size_t input_index) {
    auto abstract = GetCNodeInputAbstract(cnode, input_index);
    if (abstract == nullptr) {
        MS_LOG(ERROR) << "GetCNodeInputAbstract in GNBMM fusion.";
        return {};
    }
    std::vector<int64_t> shape = {};
    if (FetchShapeFromAbstract(abstract, &shape) != lite::RET_OK) {
        MS_LOG(ERROR) << "FetchShapeFromAbstract failed.";
        return {};
    }
    return shape;
}

int64_t GetInstanceNormGroups(const AnfNodePtr &Instance_norm_node) {
    auto scale_param = Instance_norm_node->cast<CNodePtr>()->input(kNumIndex2)->cast<ParameterPtr>();
    if (scale_param == nullptr) {
        MS_LOG(WARNING) << "scale_param is nullptr.";
        return -1;
    }
    auto scale_default_param = scale_param->default_param();
    auto scale_value = std::dynamic_pointer_cast<tensor::Tensor>(scale_default_param);
    if (scale_value == nullptr) {
        MS_LOG(WARNING) << "scale_value is nullptr.";
        return -1;
    }
    return static_cast<int64_t>(scale_value->ElementsNum());
}

}  // namespace

std::unordered_map<std::string, VectorRef> GNBMMFusionND::DefinePatterns() const {
    std::unordered_map<std::string, VectorRef> patterns;
    patterns[kNameGNBMMPatternForSDXL] = DefineGNBMMPatternForSDXL();
    return patterns;
}

const VectorRef GNBMMFusionND::DefineGNBMMPatternForSDXL() const {
    // reshape
    auto reshape_1_input_1 = std::make_shared<Var>();
    auto reshape_1_input_2 = std::make_shared<Var>();
    auto is_reshape_1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReshape>);
    auto reshape_1 = VectorRef({is_reshape_1, reshape_1_input_1, reshape_1_input_2});

    // instanceNormalization
    auto instance_norm_input_2 = std::make_shared<Var>();
    auto instance_norm_input_3 = std::make_shared<Var>();
    auto is_instance_norm = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimInstanceNorm>);
    auto instance_norm = VectorRef({is_instance_norm, reshape_1, instance_norm_input_2, instance_norm_input_3});

    // reshape
    auto reshape_2_input_2 = std::make_shared<Var>();
    auto is_reshape_2 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReshape>);
    auto reshape_2 = VectorRef({is_reshape_2, instance_norm, reshape_2_input_2});

    // mul
    auto mul_1_input_2 = std::make_shared<Var>();
    auto is_mul_1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMulFusion>);
    auto mul_1 = VectorRef({is_mul_1, reshape_2, mul_1_input_2});

    // add
    auto add_input_2 = std::make_shared<CondVar>(IsParamNode);
    auto is_add = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimAddFusion>);
    auto add = VectorRef({is_add, mul_1, add_input_2});

    // transpose
    auto transpose_param = std::make_shared<Var>();
    auto is_transpose = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimTranspose>);
    auto transpose = VectorRef({is_transpose, add, transpose_param});

    // reshape
    auto reshape_3_input_2 = std::make_shared<Var>();
    auto is_reshape_3 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReshape>);
    auto reshape_3 = VectorRef({is_reshape_3, transpose, reshape_3_input_2});

    // matmul
    auto matmul_input_2 = std::make_shared<Var>();
    auto is_matmul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMatMulFusion>);
    auto matmul = VectorRef({is_matmul, reshape_3, matmul_input_2});

    // add
    auto add_1_input_1 = std::make_shared<CondVar>(IsParamNode);
    auto is_add_1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimAddFusion>);
    MS_CHECK_TRUE_RET(is_add_1 != nullptr, {});
    auto add_1 = VectorRef({is_add_1, add_1_input_1, matmul});

    return add_1;
}


CNodePtr GNBMMFusionND::ReshapeCNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node) const {
    std::vector<int32_t> shape_1d = {0};
    auto shape_parm_node = BuildIntVecParameterNode(func_graph, shape_1d, node->fullname_with_scope() + "_shape_param");

    MS_CHECK_TRUE_MSG(shape_parm_node != nullptr, nullptr, "create shape_parm_node return nullptr");
    std::vector<AnfNodePtr> op_inputs;

    if (utils::isa<ParameterPtr>(node)) {
        auto reshape_input_1 = node->cast<ParameterPtr>();
        op_inputs = {reshape_input_1, shape_parm_node};
    } else {
        MS_LOG(ERROR) << "node is not ParameterPtr.";
        return nullptr;
    }

    auto reshape_prim = std::make_shared<ops::Reshape>();
    MS_CHECK_TRUE_MSG(reshape_prim != nullptr, nullptr, "create reshape_prim return nullptr");

    auto reshape_prim_c = reshape_prim->GetPrim();
    MS_CHECK_TRUE_MSG(reshape_prim_c != nullptr, nullptr, "create prim_c return nullptr");

    auto reshape_node = func_graph->NewCNode(reshape_prim_c, op_inputs);
    MS_CHECK_TRUE_MSG(reshape_node != nullptr, nullptr, "create node return nullptr");

    reshape_node->set_fullname_with_scope(node->fullname_with_scope() + "_GNBMM_reshape");
    if (node->abstract() != nullptr) {
        reshape_node->set_abstract(node->abstract()->Clone());
    }

    auto manager = Manage(func_graph);
    (void)manager->Replace(node, reshape_node);
    return reshape_node;
}

CNodePtr GNBMMFusionND::CreateGNBMMNodeForSDXL(const std::string &pattern_name,
                                               const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                               const EquivPtr &equiv) const {

    MS_CHECK_TRUE_RET(node != nullptr, nullptr);
    auto cnode = node->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(cnode != nullptr, nullptr);

    auto add_2 = cnode;

    auto matmul = add_2->input(kNumIndex2)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(matmul != nullptr, nullptr);

    auto reshape_3 = matmul->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(reshape_3 != nullptr, nullptr);

    auto transpose = reshape_3->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(transpose != nullptr, nullptr);

    auto add_1 = transpose->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(add_1 != nullptr, nullptr);

    auto mul = add_1->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(mul != nullptr, nullptr);

    auto reshape_2 = mul->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(reshape_2 != nullptr, nullptr);

    auto instance_norm = reshape_2->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(instance_norm != nullptr, nullptr);

    auto reshape_1 = instance_norm->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(reshape_1 != nullptr, nullptr);

    auto subgraph_input = reshape_1->input(kNumIndex1)->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(subgraph_input != nullptr, nullptr);

    // gamma and beta reshape 1D: C
    auto gamma_3D = mul->input(kNumIndex2);
    MS_CHECK_TRUE_RET(gamma_3D != nullptr, nullptr);
    auto gamma_1D = ReshapeCNode(func_graph, gamma_3D);
    MS_CHECK_TRUE_RET(gamma_1D != nullptr, nullptr);

    auto beta_3D = add_1->input(kNumIndex2);
    MS_CHECK_TRUE_RET(beta_3D != nullptr, nullptr);
    auto beta_1D = ReshapeCNode(func_graph, beta_3D);
    MS_CHECK_TRUE_RET(beta_1D != nullptr, nullptr);

    auto weight = matmul->input(kNumIndex2);
    MS_CHECK_TRUE_RET(weight != nullptr, nullptr);
    auto bias = add_2->input(kNumIndex1);
    MS_CHECK_TRUE_RET(bias != nullptr, nullptr);

    auto input_shape = GetTensorShape(reshape_1, kNumIndex1);
    if (std::find(input_shape.begin(), input_shape.end(), -1) != input_shape.end()) {
        MS_LOG(ERROR) << "GNBMM does not support dynamic shapes";
        return nullptr;
    }

    auto instance_norm_prim = GetCNodePrimitive(instance_norm);
    auto num_groups = GetInstanceNormGroups(instance_norm);
    auto gnbmm_prim = std::make_shared<ops::Custom>();
    float eps_value = GetValue<float>(instance_norm_prim->GetAttr(kAttrEpsilon));
    MS_CHECK_TRUE_RET(gnbmm_prim != nullptr, nullptr);
    std::vector<std::string> input_names = {"x", "gamma", "beta", "weight", "bias"};
    std::vector<std::string> output_names = {"z"};
    gnbmm_prim->set_type("GNBMM");
    gnbmm_prim->AddAttr("input_names", api::MakeValue(input_names));
    gnbmm_prim->AddAttr("output_names", api::MakeValue(output_names));
    gnbmm_prim->AddAttr("num_groups", api::MakeValue(static_cast<int32_t>(num_groups)));
    // gnbmm_prim->AddAttr("eps", api::MakeValue(kNumEps));
    gnbmm_prim->AddAttr("eps", api::MakeValue(eps_value));
    gnbmm_prim->AddAttr("reg_op_name", api::MakeValue("GNBMM"));

    if (gnbmm_prim == nullptr) {
        MS_LOG(ERROR) << "new GNBMM prim failed.";
        return nullptr;
    }

    auto GNBMM_prim_c = gnbmm_prim->GetPrim();
    if (GNBMM_prim_c == nullptr) {
        MS_LOG(ERROR) << "GNBMM_prim_c is nullptr.";
        return nullptr;
    }

    auto gnbmm_cnode = func_graph->NewCNode(GNBMM_prim_c, {subgraph_input, gamma_1D, beta_1D, weight, bias});

    if (gnbmm_cnode == nullptr) {
        MS_LOG(ERROR) << "new GNBMM cnode failed.";
        return nullptr;
    }

    gnbmm_cnode->set_fullname_with_scope(node->fullname_with_scope() + "_gnbmm_sd");

    if (node->abstract() != nullptr) {
        gnbmm_cnode->set_abstract(node->abstract()->Clone());
    }

    if (gnbmm_cnode == nullptr) {
        MS_LOG(ERROR) << "gnbmm_cnode failed";
        return nullptr;
    }

    auto manager = Manage(func_graph);
    (void)manager->Replace(cnode, gnbmm_cnode);
    return gnbmm_cnode;
}

AnfNodePtr GNBMMFusionND::Process(const std::string &patten_name, const FuncGraphPtr &func_graph,
                                  const AnfNodePtr &node, const EquivPtr &equiv) const {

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

    CNodePtr gnbmm_node = nullptr;

    if (patten_name == kNameGNBMMPatternForSDXL) {
        gnbmm_node = CreateGNBMMNodeForSDXL(patten_name, func_graph, node, equiv);
    } else {
        MS_LOG(ERROR) << " not pattern.";
    }
    if (gnbmm_node == nullptr) {
        MS_LOG(ERROR) << "Create GNBMM is nullptr.";
        return nullptr;
    }
    return gnbmm_node;
}


} // namespace mindspore::opt
