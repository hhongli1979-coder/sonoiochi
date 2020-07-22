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

#include <memory>
#include "mindspore/ccsrc/utils/utils.h"
#include "conv_biasadd_fusion.h"
#include "mindspore/lite/src/pass/common/utils.h"


namespace mindspore {
namespace opt {

const BaseRef ConvBiasaddFusion::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VarPtr W = std::make_shared<Var>();
  VarPtr B = std::make_shared<Var>();
  CheckIfVarIsNull(X);
  CheckIfVarIsNull(W);
  CheckIfVarIsNull(B);

  const auto prim_bias_add = std::make_shared<Primitive>(kBiasAddOpName);
  return VectorRef({prim_bias_add, VectorRef({prim::kPrimConv2D, X, W}), B});
  }

const AnfNodePtr ConvBiasaddFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                              const EquivPtr &) const {
  CheckIfFuncGraphIsNull(func_graph);

  CheckIfAnfNodeIsNull(node);
  auto cnode = node->cast<CNodePtr>();
  CheckIfCNodeIsNull(cnode);
  CheckInputSize(cnode, 3);   //[op, conv_node, bias_node]

  AnfNodePtr conv_node_anf = cnode->input(1);
  CheckIfAnfNodeIsNull(conv_node_anf);
  auto conv_node = conv_node_anf->cast<CNodePtr>();
  CheckIfCNodeIsNull(conv_node);
  CheckInputSize(conv_node, 3);    //[op, X, W]

  conv_node->add_input(cnode->input(2));

  auto primitive = conv_node->input(0)->cast<ValueNodePtr>()->value()->cast<PrimitivePtr>();
  primitive->set_attr("has_bias", MakeValue(true));
  //auto primitive = matmul_node->input(0)->cast<PrimitivePtr>();  is OK???
  //auto primitive = AnfAlgo::GetCNodePrimitive(conv_node_anf);
  //AnfAlgo::SetNodeAttr("has_bias", MakeValue(true), conv_node_anf);

  return conv_node_anf;
}

}  // namespace opt
}  // namespace mindspore
