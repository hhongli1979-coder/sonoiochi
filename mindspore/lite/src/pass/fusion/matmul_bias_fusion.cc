/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "mindspore/lite/schema/inner/model_generated.h"
#include "mindspore/lite/tools/converter/primitive_t_value.h"
#include "matmul_bias_fusion.h"
#include <memory>
#include "mindspore/ccsrc/utils/utils.h"
#include "matmul_bias_fusion.h"
#include "mindspore/lite/src/pass/common/utils.h"


namespace mindspore {
namespace opt {

const BaseRef MatmulBiasFusion::DefinePattern() const {
  VarPtr X0 = std::make_shared<Var>();
  VarPtr X1 = std::make_shared<Var>();
  VarPtr X2 = std::make_shared<Var>();
  CheckIfVarIsNull(X0);
  CheckIfVarIsNull(X1);
  CheckIfVarIsNull(X2);

  const auto prim_bias_add = std::make_shared<Primitive>(kBiasAddOpName);
  return VectorRef({prim_bias_add, VectorRef({prim::kPrimMatMul, X0, X1}), X2});
}

const AnfNodePtr MatmulBiasFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node, const EquivPtr &) const {
  CheckIfFuncGraphIsNull(func_graph);

  CheckIfAnfNodeIsNull(node);
  auto cnode = node->cast<CNodePtr>();
  CheckIfCNodeIsNull(cnode);
  CheckInputSize(cnode, 3);   //[op, matmul_node, bias_node]

  AnfNodePtr matmul_node_anf = cnode->input(1);
  CheckIfAnfNodeIsNull(matmul_node_anf);
  auto matmul_node = matmul_node_anf->cast<CNodePtr>();
  CheckIfCNodeIsNull(matmul_node);
  CheckInputSize(cnode, 3);   //[op, X0, X1]

  matmul_node->add_input(cnode->input(2));

  //auto primitive = (lite::PrimitiveTValue *)(matmul_node->input(0)->cast<ValueNodePtr>()->value().get());
  //primitive->GetPrimitiveT()->value.AsMatMul()->hasBias=true;

  return matmul_node_anf;
}

}  // namespace opt
}  // namespace mindspore
