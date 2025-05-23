
/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ir_fusion_infer/gmm_swiglu_dynamic_quant_fusion.h"

#include <string>
#include <vector>
#include <set>

#include "backend/common/pass/common/gllo_utils.h"
#include "utils/ms_context.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "ir/primitive.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/optimizer/helper.h"
#include "utils/shape_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "mindspore/ops/op_def/array_ops.h"

namespace mindspore {
namespace opt {
std::vector<std::string> GmmSwiGLUDynamicQuantFusion::MustExistPrimitiveName() const {
  std::vector<std::string> ret{prim::kPrimSwiGLUDynamicQuant->name(), prim::kPrimGroupedMatmulV4->name()};
  return ret;
}

const BaseRef GmmSwiGLUDynamicQuantFusion::DefinePattern() const {
  auto antiquant_scale = std::make_shared<Var>();
  auto antiquant_offset = std::make_shared<Var>();
  auto activation_input = std::make_shared<Var>();
  auto activation_quant_scale = std::make_shared<Var>();
  auto activation_quant_offset = std::make_shared<Var>();

  auto split_item = std::make_shared<CondVar>(IsConstant);
  auto group_type = std::make_shared<CondVar>(IsConstant);
  auto act_type = std::make_shared<CondVar>(IsConstant);
  group_list_type_ = std::make_shared<CondVar>(IsConstant);

  auto gmm = VectorRef({prim::kPrimGroupedMatmulV4, x_, w_, bias_, scale_, offset_, antiquant_scale, antiquant_offset,
                        pertoken_scale_, group_list_, activation_input, activation_quant_scale, activation_quant_offset,
                        split_item, group_type, group_list_type_, act_type});
  auto idx0 = std::make_shared<CondVar>(IsConstant);
  auto gmm_out0_getitem = VectorRef({prim::kPrimTupleGetItem, gmm, idx0});

  auto shape_tensor = std::make_shared<Var>();
  auto reshape = VectorRef({prim::kPrimReshapeExt, gmm_out0_getitem, shape_tensor});

  auto swiglu_dynamic_quant = VectorRef({prim::kPrimSwiGLUDynamicQuant, reshape, smooth_scale_});
  return swiglu_dynamic_quant;
}

CNodePtr GmmSwiGLUDynamicQuantFusion::CreateGmmSwiGLUDynamicQuantNode(const FuncGraphPtr &func_graph,
                                                                      const AnfNodePtr &node,
                                                                      const EquivPtr &equiv) const {
  MS_LOG(DEBUG) << "start create GMM SwiGLU DynamicQuant node";
  MS_ASSERT(func_graph != nullptr && node != nullptr && equiv != nullptr);

  auto x_node = utils::cast<AnfNodePtr>((*equiv)[x_]);
  MS_EXCEPTION_IF_NULL(x_node);
  auto w_node = utils::cast<AnfNodePtr>((*equiv)[w_]);
  MS_EXCEPTION_IF_NULL(w_node);
  const std::set<TypeId> support_dtype = {kNumberTypeInt8};
  if (!(CheckSupportDataType(x_node, support_dtype) && CheckSupportDataType(w_node, support_dtype))) {
    MS_LOG(INFO) << "'x' and 'weight' only support int8.";
    return nullptr;
  }

  auto bias_node = utils::cast<AnfNodePtr>((*equiv)[bias_]);
  MS_EXCEPTION_IF_NULL(bias_node);
  auto offset_node = utils::cast<AnfNodePtr>((*equiv)[offset_]);
  MS_EXCEPTION_IF_NULL(offset_node);
  if (!IsValueNode<None>(bias_node) || !IsValueNode<None>(offset_node)) {
    MS_LOG(INFO) << "Currently, do not support 'bias' and 'offset'.";
    return nullptr;
  }

  auto scale_node = utils::cast<AnfNodePtr>((*equiv)[scale_]);
  MS_EXCEPTION_IF_NULL(scale_node);
  auto pertoken_scale_node = utils::cast<AnfNodePtr>((*equiv)[pertoken_scale_]);
  MS_EXCEPTION_IF_NULL(pertoken_scale_node);
  if (IsValueNode<None>(pertoken_scale_node)) {
    MS_LOG(INFO) << "'pertoken_scale' is none.";
    return nullptr;
  }

  auto group_list_node = utils::cast<AnfNodePtr>((*equiv)[group_list_]);
  MS_EXCEPTION_IF_NULL(group_list_node);
  auto group_list_type = GetValue<int64_t>(GetValueNode(utils::cast<AnfNodePtr>((*equiv)[group_list_type_])));
  if (group_list_type != 0) {
    MS_LOG(INFO) << "'group_list_type' only support 0, but got " << group_list_type;
    return nullptr;
  }

  auto x_getitem_prim = std::make_shared<Primitive>(prim::kPrimTupleGetItem->name());
  auto w_getitem_prim = std::make_shared<Primitive>(prim::kPrimTupleGetItem->name());
  auto scale_getitem_prim = std::make_shared<Primitive>(prim::kPrimTupleGetItem->name());
  auto pertoken_scale_getitem_prim = std::make_shared<Primitive>(prim::kPrimTupleGetItem->name());
  auto x_getitem = func_graph->NewCNode({NewValueNode(x_getitem_prim), x_node, NewValueNode(MakeValue((int64_t)0))});
  auto w_getitem = func_graph->NewCNode({NewValueNode(w_getitem_prim), w_node, NewValueNode(MakeValue((int64_t)0))});
  auto scale_getitem =
    func_graph->NewCNode({NewValueNode(scale_getitem_prim), scale_node, NewValueNode(MakeValue((int64_t)0))});
  auto pertoken_scale_getitem = func_graph->NewCNode(
    {NewValueNode(pertoken_scale_getitem_prim), pertoken_scale_node, NewValueNode(MakeValue((int64_t)0))});
  x_getitem->set_scope(x_node->scope());
  w_getitem->set_scope(w_node->scope());
  scale_getitem->set_scope(scale_node->scope());
  pertoken_scale_getitem->set_scope(pertoken_scale_node->scope());
  auto x_build_info = GenerateKernelBuildInfo(x_getitem);
  AnfAlgo::SetSelectKernelBuildInfo(x_build_info, x_getitem.get());
  auto w_build_info = GenerateKernelBuildInfo(w_getitem);
  AnfAlgo::SetSelectKernelBuildInfo(w_build_info, w_getitem.get());
  auto scale_build_info = GenerateKernelBuildInfo(scale_getitem);
  AnfAlgo::SetSelectKernelBuildInfo(scale_build_info, scale_getitem.get());
  auto pertoken_scale_build_info = GenerateKernelBuildInfo(pertoken_scale_getitem);
  AnfAlgo::SetSelectKernelBuildInfo(pertoken_scale_build_info, pertoken_scale_getitem.get());

  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto gmm_swiglu_dynamic_quant_prim = std::make_shared<Primitive>(prim::kPrimGroupedMatmulSwigluQuant->name());
  auto bias_none = kernel_graph->NewValueNode(kNone->ToAbstract(), kNone);
  auto offset_none = kernel_graph->NewValueNode(kNone->ToAbstract(), kNone);
  kernel_graph->AddValueNodeToGraph(bias_none);
  kernel_graph->AddValueNodeToGraph(offset_none);
  std::vector<AnfNodePtr> gmm_swiglu_dynamic_quant_inputs = {NewValueNode(gmm_swiglu_dynamic_quant_prim),
                                                             x_getitem,
                                                             w_getitem,
                                                             scale_getitem,
                                                             pertoken_scale_getitem,
                                                             group_list_node,
                                                             bias_none,
                                                             offset_none};

  auto gmm_swiglu_dynamic_quant = func_graph->NewCNode(gmm_swiglu_dynamic_quant_inputs);
  MS_EXCEPTION_IF_NULL(gmm_swiglu_dynamic_quant);

  std::vector<TypeId> out_types;
  std::vector<BaseShapePtr> out_shapes;
  auto quant_out_type = common::AnfAlgo::GetOutputInferDataType(node, 0);
  auto quant_out_shape = AnfAlgo::GetOutputDetailShape(node, 0);
  auto out_scale_type = common::AnfAlgo::GetOutputInferDataType(node, 1);
  auto out_scale_shape = AnfAlgo::GetOutputDetailShape(node, 1);
  out_types.push_back(quant_out_type);
  out_shapes.push_back(quant_out_shape);
  out_types.push_back(out_scale_type);
  out_shapes.push_back(out_scale_shape);
  out_types.push_back(out_scale_type);
  out_shapes.push_back(out_scale_shape);
  common::AnfAlgo::SetOutputTypeAndDetailShape(out_types, out_shapes, gmm_swiglu_dynamic_quant.get());
  gmm_swiglu_dynamic_quant->set_scope(node->scope());
  auto build_info = GenerateKernelBuildInfo(gmm_swiglu_dynamic_quant);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, gmm_swiglu_dynamic_quant.get());
  MS_LOG(DEBUG) << "create Gmm SwiGLU DynamicQuant node success.";
  return gmm_swiglu_dynamic_quant;
}

const AnfNodePtr GmmSwiGLUDynamicQuantFusion::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                      const EquivPtr &equiv) const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->IsEnableInferBoost()) {
    return nullptr;
  }

  auto soc = ms_context->ascend_soc_version();
  if (!soc.empty() && soc.find("ascend910_93") == std::string::npos && soc.find("ascend910b") == std::string::npos) {
    MS_LOG(INFO) << "GmmSwiGLUDynamicQuantFusion does not support " << soc;
    return nullptr;
  }

  auto env = common::GetEnv("MS_INTERNAL_ENABLE_NZ_OPS");
  if (env.find("GroupedMatmulSwigluQuant") == std::string::npos) {
    MS_LOG(INFO) << "'GroupedMatmulSwigluQuant' is not set to 'MS_INTERNAL_ENABLE_NZ_OPS' environment variable.";
    return nullptr;
  }

  auto cnode = CreateGmmSwiGLUDynamicQuantNode(graph, node, equiv);
  if (cnode == nullptr) {
    MS_LOG(DEBUG) << "create gmm swiglu dynamic quant node failed.";
    return nullptr;
  }
  return cnode;
}
}  // namespace opt
}  // namespace mindspore
