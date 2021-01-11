/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "tools/optimizer/graph/tflite_inputs_order_exchange_pass.h"
#include <vector>
#include <memory>
#include "c_ops/fusion/pad_fusion.h"
#include "tools/converter/quant_param_holder.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quantizer/quant_cast.h"

namespace mindspore::opt {
namespace {
constexpr size_t split_inputs_size = 3;
}  // namespace
bool TfliteInputsOrderExchangePass::Run(const FuncGraphPtr &graph) {
  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto primitive_c = GetValueNode<std::shared_ptr<PrimitiveC>>(cnode->input(0));
    if (CheckPrimitiveType(node, prim::kPrimConv2dTransposeFusion)) {
      cnode->set_input(1, cnode->input(3));
      auto inputs = cnode->inputs();
      inputs.pop_back();
      cnode->set_inputs(inputs);

      auto input_quant_params_ptr = primitive_c->GetAttr("quant_params");
      if (input_quant_params_ptr == nullptr) {
        continue;
      }
      auto input_quant_params_holder = input_quant_params_ptr->cast<lite::QuantParamHolderPtr>();
      if (input_quant_params_holder == nullptr) {
        MS_LOG(ERROR) << "quant param is invalid.";
        return false;
      }
      auto input_quant_params = input_quant_params_holder->input_quant_params();
      input_quant_params[0] = input_quant_params.at(2);
      input_quant_params.pop_back();
      input_quant_params_holder->set_input_quant_params(input_quant_params);
      continue;
    }

    if (CheckPrimitiveType(node, prim::kPrimSplit) && cnode->inputs().size() == split_inputs_size) {
      cnode->set_input(1, cnode->input(2));
      auto inputs = cnode->inputs();
      inputs.pop_back();
      cnode->set_inputs(inputs);

      auto input_quant_params_ptr = primitive_c->GetAttr("quant_params");
      if (input_quant_params_ptr == nullptr) {
        continue;
      }
      auto input_quant_params_holder = input_quant_params_ptr->cast<lite::QuantParamHolderPtr>();
      if (input_quant_params_holder == nullptr) {
        MS_LOG(ERROR) << "quant param is invalid.";
        return false;
      }
      auto input_quant_params = input_quant_params_holder->input_quant_params();
      input_quant_params[0] = input_quant_params.at(1);
      input_quant_params.pop_back();
      input_quant_params_holder->set_input_quant_params(input_quant_params);
      continue;
    }

    if (CheckPrimitiveType(node, prim::kPrimReduceFusion) || CheckPrimitiveType(node, prim::kPrimArgMinFusion) ||
        CheckPrimitiveType(node, prim::kPrimArgMaxFusion) || CheckPrimitiveType(node, prim::kPrimSpaceToBatch) ||
        CheckPrimitiveType(node, prim::kPrimBatchToSpace) || CheckPrimitiveType(node, prim::kPrimSpaceToBatchND) ||
        CheckPrimitiveType(node, prim::kPrimBatchToSpaceND) || CheckPrimitiveType(node, prim::kPrimSpaceToDepth) ||
        (CheckPrimitiveType(node, prim::kPrimPadFusion) &&
         GetValueNode<std::shared_ptr<mindspore::PadFusion>>(node->cast<CNodePtr>()->input(0))->get_padding_mode() ==
           mindspore::CONSTANT) ||
        CheckPrimitiveType(node, prim::kPrimResize)) {  // need to edit
      //         primitive_c->primitiveT()->value.AsResize() != nullptr &&
      //         primitive_c->primitiveT()->value.AsResize()->newHeight != 0 &&
      //         primitive_c->primitiveT()->value.AsResize()->newWidth != 0)) {
      std::vector<AnfNodePtr> new_inputs;
      new_inputs.emplace_back(cnode->input(0));
      new_inputs.emplace_back(cnode->input(1));
      cnode->set_inputs(new_inputs);
      continue;
    }
  }
  return true;
}
}  // namespace mindspore::opt
