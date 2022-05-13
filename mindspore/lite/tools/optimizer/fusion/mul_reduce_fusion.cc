//
// Created by x00576303 on 2022/5/13.
//
#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/mul_reduce_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/fusion/mat_mul_fusion.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace opt {
const BaseRef MulReduceFusion::DefinePattern() const {
  auto is_mul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMulFusion>);
  MS_CHECK_TRUE_RET(is_mul != nullptr, {});
  auto is_reduce = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimReduceFusion>);
  MS_CHECK_TRUE_RET(is_reduce != nullptr, {});
  auto is_param = std::make_shared<CondVar>(IsParamNode);
  MS_CHECK_TRUE_RET(is_param != nullptr, {});
  auto mul = VectorRef({is_mul, std::make_shared<Var>(), std::make_shared<Var>()});
  return VectorRef({is_reduce, mul, is_param});
}

const AnfNodePtr MulReduceFusion::Process(const FuncGraphPtr &func, const AnfNodePtr &node, const EquivPtr &) const {
  auto matmul_prim = std::make_shared<ops::MatMulFusion>();
  MS_CHECK_TRUE_RET(matmul_prim != nullptr, nullptr);
  auto matmul_prim_c = matmul_prim->GetPrim();
  MS_CHECK_TRUE_RET(matmul_prim_c != nullptr, nullptr);
  matmul_prim->set_transpose_a(true);
  matmul_prim->set_transpose_b(false);
  auto reduce_cnode = node->cast<CNodePtr>();
  auto matmul_cnode = reduce_cnode->input(1)->cast<CNodePtr>();
  auto src_value_node = matmul_cnode->input(0)->cast<ValueNodePtr>();
  src_value_node->set_value(matmul_prim_c);
  auto first_input = matmul_cnode->input(1);
  auto manager = func->manager();
  manager->SetEdge(matmul_cnode, 1, matmul_cnode->input(2));
  manager->SetEdge(matmul_cnode, 2, first_input);
  return matmul_cnode;
}
}  // namespace opt
}  // namespace mindspore
