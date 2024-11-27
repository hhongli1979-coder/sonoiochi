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
#include <vector>
#include <string>

#include "utils/ms_context.h"
#include "mindspore/ops/op_def/nn_optimizer_ops.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "ir/primitive.h"
#include "include/common/utils/utils.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/optimizer/optimizer.h"
#include "mindspore/ops/infer/ops_func_impl/matmul_allreduce_add_rmsnorm.h"
#include "plugin/device/ascend/optimizer/common/gllo_utils.h"
#include "ops_utils/op_utils.h"
#include "ir/anf.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "plugin/device/ascend/optimizer/ir_fusion_infer/matmul_allreduce_add_rmsnorm_fusion.h"

namespace mindspore {
namespace opt {
const BaseRef MatMulAllReduceAddRmsNormFusion::DefinePattern() const {
  auto transpose_a = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(transpose_a != nullptr, {});
  auto transpose_b = std::make_shared<Var>();
  MS_CHECK_TRUE_RET(transpose_b != nullptr, {});
  VectorRef matmul = VectorRef({prim::kPrimMatMul, x1_, x2_, transpose_a, transpose_b});
  VectorRef allreduce = VectorRef({prim::kPrimAllReduce, matmul});
  VarPtr shape_tuple = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(shape_tuple != nullptr, {});
  VectorRef make_tuple = VectorRef({prim::kPrimMakeTuple, shape_tuple});
  VectorRef reshape = VectorRef({prim::kPrimReshape, allreduce, make_tuple});
  VectorRef add = VectorRef({prim::kPrimAdd, residual_, reshape});
  VectorRef rmsnorm = VectorRef({prim::kPrimRmsNorm, add, gamma_, eps_});
  return rmsnorm;
}

AnfNodePtr NewTransposeNode(const FuncGraphPtr &func_graph, const AnfNodePtr &x2, const AnfNodePtr &node,
                            const TypeId &add_result_type) {
  MS_LOG(INFO) << "start to create Transpose node.";
  auto prim = std::make_shared<Primitive>("Transpose");
  ShapeVector perm_vec{1, 0};
  std::vector<AnfNodePtr> inputs = {NewValueNode(prim), x2, CreateShapeValueNode(func_graph, perm_vec, false)};
  auto transpose_cnode = func_graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(transpose_cnode);

  std::vector<TypeId> transpose_types;
  std::vector<BaseShapePtr> transpose_shapes;
  ShapeVector x2_shape_vector;
  x2_shape_vector = x2->Shape()->GetShapeVector();
  std::reverse(x2_shape_vector.begin(), x2_shape_vector.end());
  auto transpose_shape = x2->Shape()->Clone();
  MS_EXCEPTION_IF_NULL(transpose_shape);
  transpose_shape->SetShapeVector(x2_shape_vector);
  transpose_types.push_back(add_result_type);
  transpose_shapes.push_back(transpose_shape);

  common::AnfAlgo::SetOutputTypeAndDetailShape(transpose_types, transpose_shapes, transpose_cnode.get());
  transpose_cnode->set_scope(node->scope());
  auto build_info = GenerateKernelBuildInfo(transpose_cnode);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, transpose_cnode.get());
  MS_LOG(INFO) << "create Transpose node success.";
  return transpose_cnode;
}

CNodePtr MatMulAllReduceAddRmsNormFusion::CreateMatMulAllReduceAddRmsNormNode(const FuncGraphPtr &func_graph,
                                                                              const AnfNodePtr &node,
                                                                              const EquivPtr &equiv,
                                                                              const TypeId &add_result_type) const {
  MS_LOG(INFO) << "start to create MatMulAllReduceAddRmsNorm node.";
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);

  auto x1 = utils::cast<AnfNodePtr>((*equiv)[x1_]);
  auto x2 = utils::cast<AnfNodePtr>((*equiv)[x2_]);

  // create empty bias node
  TypeId bias_tensor_type = kNumberTypeFloat16;
  std::vector<int64_t> bias_tensor_shape = {0};
  auto empty_bias_tensor = std::make_shared<tensor::Tensor>(bias_tensor_type, bias_tensor_shape);
  auto bias = CreateValueNodeWithKernelInfo(func_graph, empty_bias_tensor);

  auto residual = utils::cast<AnfNodePtr>((*equiv)[residual_]);
  auto gamma = utils::cast<AnfNodePtr>((*equiv)[gamma_]);
  auto eps = utils::cast<AnfNodePtr>((*equiv)[eps_]);

  auto add_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  auto reshape_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(add_node), 1);
  auto allreduce_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(reshape_node), 0);
  auto matmul_node = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(allreduce_node), 0);

  auto allreduce_cnode = allreduce_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(allreduce_cnode);
  auto allreduce_prim = GetCNodePrimitive(allreduce_cnode);
  auto group_ptr = allreduce_prim->GetAttr(kAttrNameGroup);
  auto reduce_op_ptr = allreduce_prim->GetAttr(kAttrNameOp);
  if (GetValue<std::string>(reduce_op_ptr) != "sum") {
    return nullptr;
  }
  auto group = CreateValueNodeWithKernelInfo(func_graph, group_ptr);
  auto reduce_op = CreateValueNodeWithKernelInfo(func_graph, MakeValue<int64_t>(0));
  auto comm_turn = CreateValueNodeWithKernelInfo(func_graph, MakeValue<int64_t>(0));
  auto stream_mode = CreateValueNodeWithKernelInfo(func_graph, MakeValue<int64_t>(1));
  MS_EXCEPTION_IF_NULL(group);
  MS_EXCEPTION_IF_NULL(reduce_op);
  MS_EXCEPTION_IF_NULL(comm_turn);
  MS_EXCEPTION_IF_NULL(stream_mode);

  auto matmul_cnode = matmul_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(matmul_cnode);
  auto transpose_a_node = common::AnfAlgo::GetInputNode(matmul_cnode, 2)->cast<ValueNodePtr>();
  auto transpose_b_node = common::AnfAlgo::GetInputNode(matmul_cnode, 3)->cast<ValueNodePtr>();
  auto transpose_a = GetValue<bool>(transpose_a_node->value());
  auto transpose_b = GetValue<bool>(transpose_b_node->value());

  if (transpose_a) {
    MS_LOG(INFO) << "only support transpose_a=False, but got transpose_a=True.";
    return nullptr;
  }

  AnfNodePtr transposed_x2 = x2;
  if (transpose_b) {
    transposed_x2 = NewTransposeNode(func_graph, x2, node, add_result_type);
  }

  auto prim = std::make_shared<Primitive>("MatmulAllReduceAddRmsNorm");
  std::vector<AnfNodePtr> inputs;
  inputs = {NewValueNode(prim), x1,        transposed_x2, bias, residual, gamma, eps, group,
            reduce_op,          comm_turn, stream_mode};
  auto matmulallreduceaddrmsnorm_cnode = func_graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(matmulallreduceaddrmsnorm_cnode);
  MS_LOG(INFO) << "create MatMulAllReduceAddRmsNorm node success.";

  return matmulallreduceaddrmsnorm_cnode;
}

const AnfNodePtr MatMulAllReduceAddRmsNormFusion::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                          const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(equiv);

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->IsEnableInferBoost()) {
    return nullptr;
  }

  const std::string fusion_op_name = "MatmulAllReduceAddRmsNorm";
  auto enable_op_list = ms_context->ms_internal_enable_custom_kernel_list();
  bool enable_matmul_allreduce_addrmsnorm =
    (std::find(enable_op_list.begin(), enable_op_list.end(), fusion_op_name) != enable_op_list.end());
  if (!enable_matmul_allreduce_addrmsnorm) {
    return nullptr;
  }

  auto add = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  MS_EXCEPTION_IF_NULL(add);
  auto rms_norm = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(rms_norm);

  std::vector<TypeId> add_result_types;
  std::vector<BaseShapePtr> add_result_shapes;
  add_result_types.push_back(common::AnfAlgo::GetOutputInferDataType(add, 0));
  add_result_shapes.push_back(AnfAlgo::GetOutputDetailShape(add, 0));

  auto matmulallreduceaddrmsnorm_cnode = CreateMatMulAllReduceAddRmsNormNode(graph, node, equiv, add_result_types[0]);
  MS_EXCEPTION_IF_NULL(matmulallreduceaddrmsnorm_cnode);

  std::vector<TypeId> types;
  std::vector<BaseShapePtr> shapes;
  types.push_back(add_result_types[0]);
  shapes.push_back(add_result_shapes[0]);
  size_t output_num = AnfAlgo::GetOutputElementNum(node);
  for (size_t i = 0; i < output_num - 1; i++) {
    types.push_back(add_result_types[0]);
    shapes.push_back(add_result_shapes[0]);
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
  add_result->set_scope(add->scope());
  build_info = GenerateKernelBuildInfo(add_result);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, add_result.get());

  auto prim_getitem2 = std::make_shared<Primitive>("TupleGetItem");
  std::vector<AnfNodePtr> rms_norm_result_inputs = {NewValueNode(prim_getitem2), matmulallreduceaddrmsnorm_cnode,
                                                    NewValueNode(static_cast<int64_t>(1))};
  auto rms_norm_result = graph->NewCNode(rms_norm_result_inputs);
  common::AnfAlgo::SetOutputTypeAndDetailShape(add_result_types, add_result_shapes, rms_norm_result.get());
  rms_norm_result->set_scope(rms_norm->scope());
  build_info = GenerateKernelBuildInfo(rms_norm_result);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, rms_norm_result.get());

  FuncGraphManagerPtr manager = graph->manager();
  MS_EXCEPTION_IF_NULL(matmulallreduceaddrmsnorm_cnode);

  // replace
  (void)manager->Replace(add, add_result);
  (void)manager->Replace(rms_norm, rms_norm_result);
  MS_LOG(INFO) << "process MatMulAllReduceAddRmsNormFusion success.";
  return matmulallreduceaddrmsnorm_cnode;
}
}  // namespace opt
}  // namespace mindspore
