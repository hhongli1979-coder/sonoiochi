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

#include "plugin/device/ascend/optimizer/ir_fusion/matmul_allreduce_add_rmsnorm_fusion.h"

#include <vector>
#include <string>

#include "mindspore/core/utils/ms_context.h"
#include "mindspore/ops/op_def/nn_optimizer_ops.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "ir/primitive.h"
#include "include/common/utils/utils.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/optimizer/optimizer.h"
#include "mindspore/ops/infer/ops_func_impl/matmul_allreduce_addrmsnorm.h"
#include "plugin/device/ascend/optimizer/common/gllo_utils.h"
#include "ops_utils/op_utils.h"
#include "mindspore/core/ir/anf.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"


namespace mindspore {
namespace opt {

const BaseRef MatMulAllReduceAddRmsNormFusion::DefinePattern() const {
  MS_LOG(WARNING) << "call MatMulAllReduceAddRmsNormFusion::DefinePattern start";
  VectorRef matmul_ref = VectorRef({prim::kPrimMatMulExt, x1_, x2_});
  VectorRef add_ref1 = VectorRef({prim::kPrimAdd, matmul_ref, bias_});
  VectorRef allreduce_ref = VectorRef({prim::kPrimAllReduce, add_ref1});
  VectorRef add_ref2 = VectorRef({prim::kPrimAdd, allreduce_ref, residual_});
  VectorRef pattern_ref = VectorRef({prim::kPrimRmsNorm, add_ref2, gamma_, eps_});
  MS_LOG(WARNING) << "call MatMulAllReduceAddRmsNormFusion::DefinePattern end";
  return pattern_ref;
}

CNodePtr MatMulAllReduceAddRmsNormFusion::CreateMatMulAllReduceAddRmsNormNode(const FuncGraphPtr &func_graph,
                                                                                const AnfNodePtr &node,
                                                                                const EquivPtr &equiv) const {
  MS_LOG(WARNING) << "start create MatMulAllReduceAddRmsNormNode";
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);

  auto x1 = utils::cast<AnfNodePtr>((*equiv)[x1_]);
  auto x2 = utils::cast<AnfNodePtr>((*equiv)[x2_]);
  auto bias = utils::cast<AnfNodePtr>((*equiv)[bias_]);
  auto residual = utils::cast<AnfNodePtr>((*equiv)[residual_]);
  auto gamma = utils::cast<AnfNodePtr>((*equiv)[gamma_]);
  auto eps = utils::cast<AnfNodePtr>((*equiv)[eps_]);

  auto add_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  auto allreduce_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(add_node), 0);

  auto allreduce_cnode = allreduce_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(allreduce_cnode);
  auto allreduce_prim = GetCNodePrimitive(allreduce_cnode);
  auto group_ptr = allreduce_prim->GetAttr(kAttrNameGroup);
  auto group_str = GetValue<std::string>(group_ptr);
  MS_LOG(WARNING) << "group_str: ";
  MS_LOG(WARNING) << group_str;
  auto reduceOp_ptr = allreduce_prim->GetAttr(kAttrNameOp);
  auto group = CreateValueNodeWithKernelInfo(func_graph, group_ptr);
  auto reduceOp = CreateValueNodeWithKernelInfo(func_graph, reduceOp_ptr);
  auto commTurn = CreateValueNodeWithKernelInfo(func_graph, MakeValue<int64_t>(0));
  auto streamMode = CreateValueNodeWithKernelInfo(func_graph, MakeValue<int64_t>(1));
  MS_EXCEPTION_IF_NULL(group);
  MS_EXCEPTION_IF_NULL(reduceOp);
  MS_EXCEPTION_IF_NULL(commTurn);
  MS_EXCEPTION_IF_NULL(streamMode);

  auto prim = std::make_shared<Primitive>("MatmulAllReduceAddRmsNorm");
  std::vector<AnfNodePtr> inputs;
  inputs = {NewValueNode(prim), x1, x2, bias, residual, gamma, eps, group, reduceOp, commTurn, streamMode};
  auto matmulallreduceaddrmsnorm_cnode = func_graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(matmulallreduceaddrmsnorm_cnode);
  MS_LOG(WARNING) << "create MatMulAllReduceAddRmsNormNode success.";

  return matmulallreduceaddrmsnorm_cnode;
}

const AnfNodePtr MatMulAllReduceAddRmsNormFusion::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                           const EquivPtr &equiv) const {
  MS_LOG(WARNING) << "call MatMulAllReduceAddRmsNormFusion::Process start";
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(equiv);

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->IsEnableInferBoost()) {
    MS_LOG(WARNING) << "EnableInferBoost failed";
    return nullptr;
  }

  const std::string fusion_op_name = "MatmulAllReduceAddRmsNorm";
  auto enable_op_list = ms_context->ms_internal_enable_custom_kernel_list();
  bool enable_matmul_allreduce_addrmsnorm =
    (std::find(enable_op_list.begin(), enable_op_list.end(), fusion_op_name) != enable_op_list.end());
  if (!enable_matmul_allreduce_addrmsnorm) {
    MS_LOG(WARNING) << "ms_internal_enable_custom_kernel_list check failed";
    return nullptr;
  }

  auto tensor_add = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  MS_EXCEPTION_IF_NULL(tensor_add);
  auto rms_norm = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(rms_norm);
  
  auto x_dtype = common::AnfAlgo::GetPrevNodeOutputInferDataType(tensor_add, 0);
  auto residual_dtype = common::AnfAlgo::GetPrevNodeOutputInferDataType(tensor_add, 1);
  if (x_dtype != residual_dtype) {
    MS_LOG(WARNING) << "x_dtype != residual_dtype";
    return nullptr;
  }

  std::vector<TypeId> add_result_types;
  std::vector<BaseShapePtr> add_result_shapes;
  add_result_types.push_back(common::AnfAlgo::GetOutputInferDataType(tensor_add, 0));
  add_result_shapes.push_back(AnfAlgo::GetOutputDetailShape(tensor_add, 0));

  std::vector<TypeId> rms_norm_result_types;
  std::vector<BaseShapePtr> rms_norm_result_shapes;
  rms_norm_result_types.push_back(common::AnfAlgo::GetOutputInferDataType(rms_norm, 0));
  rms_norm_result_shapes.push_back(AnfAlgo::GetOutputDetailShape(rms_norm, 0));

  auto matmulallreduceaddrmsnorm_cnode = CreateMatMulAllReduceAddRmsNormNode(graph, node, equiv);
  MS_EXCEPTION_IF_NULL(matmulallreduceaddrmsnorm_cnode);

  MS_LOG(WARNING) << "match pattern success.";

  // output = [y, normOut]
  std::vector<TypeId> types;
  std::vector<BaseShapePtr> shapes;
  types.push_back(add_result_types[0]);
  shapes.push_back(add_result_shapes[0]);
  size_t output_num = AnfAlgo::GetOutputElementNum(node);
  for (size_t i = 0; i < output_num - 1; i++) {
    types.push_back(common::AnfAlgo::GetOutputInferDataType(node, i));
    shapes.push_back(AnfAlgo::GetOutputDetailShape(node, i));
  }
  
  common::AnfAlgo::SetOutputTypeAndDetailShape(types, shapes, matmulallreduceaddrmsnorm_cnode.get());
  matmulallreduceaddrmsnorm_cnode->set_scope(node->scope());

  auto build_info = GenerateKernelBuildInfo(matmulallreduceaddrmsnorm_cnode);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, matmulallreduceaddrmsnorm_cnode.get());

  auto prim_getitem1 = std::make_shared<Primitive>("TupleGetItem");
  std::vector<AnfNodePtr> add_result_inputs = {NewValueNode(prim_getitem1), matmulallreduceaddrmsnorm_cnode,
                                               NewValueNode(static_cast<int64_t>(0))};
  auto add_result = graph->NewCNode(add_result_inputs);

  common::AnfAlgo::SetOutputTypeAndDetailShape(add_result_types, add_result_shapes, add_result.get());
  add_result->set_scope(tensor_add->scope());

  auto prim_getitem2 = std::make_shared<Primitive>("TupleGetItem");
  std::vector<AnfNodePtr> rms_norm_result_inputs = {NewValueNode(prim_getitem2), matmulallreduceaddrmsnorm_cnode,
                                               NewValueNode(static_cast<int64_t>(1))};
  auto rms_norm_result = graph->NewCNode(rms_norm_result_inputs);

  common::AnfAlgo::SetOutputTypeAndDetailShape(rms_norm_result_types, rms_norm_result_shapes, rms_norm_result.get());
  rms_norm_result->set_scope(rms_norm->scope());

  build_info = GenerateKernelBuildInfo(rms_norm_result);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, rms_norm_result.get());

  FuncGraphManagerPtr manager = graph->manager();

  // replace
  (void)manager->Replace(tensor_add, add_result);
  (void)manager->Replace(rms_norm, rms_norm_result);
  MS_LOG(INFO) << "MatMulAllReduce replace success";
  MS_LOG(WARNING) << "call MatMulAllReduceAddRmsNormFusion::Process end"; 
  return matmulallreduceaddrmsnorm_cnode;
}
}  // namespace opt
}  // namespace mindspore