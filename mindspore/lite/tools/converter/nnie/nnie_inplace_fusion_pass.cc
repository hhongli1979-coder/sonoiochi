/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "tools/converter/nnie/nnie_inplace_fusion_pass.h"
#include <string>
#include "tools/converter/converter_context.h"
#include "tools/converter/nnie/deparser/caffe_node_deparser.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/fusion/activation.h"

namespace mindspore {
namespace opt {
bool NnieInplaceFusionPass::Run(const FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
      return false;
    }
    auto input_anode = cnode->input(1);
    // set different op's top_name attr
    if (opt::CheckPrimitiveType(node, prim::kPrimBatchNorm) || opt::CheckPrimitiveType(node, prim::kPrimScaleFusion)) {
      if (opt::CheckPrimitiveType(input_anode, prim::kPrimConv2DFusion) ||
          opt::CheckPrimitiveType(input_anode, prim::kPrimFullConnection) ||
          opt::CheckPrimitiveType(input_anode, prim::kPrimConv2dTransposeFusion)) {
        primitive->AddAttr(lite::kTopName, MakeValue<std::string>(input_anode->fullname_with_scope()));
      }
    } else if (opt::CheckPrimitiveType(node, prim::kPrimPRelu) ||
               opt::CheckPrimitiveType(node, prim::kPrimActivation)) {
      MS_ASSERT(input_anode != nullptr);
      primitive->AddAttr(lite::kTopName, MakeValue<std::string>(input_anode->fullname_with_scope()));
    } else {
      primitive->AddAttr(lite::kTopName, MakeValue<std::string>(cnode->fullname_with_scope()));
    }

    // process special case when input anode is batch_norm or scale
    if (opt::CheckPrimitiveType(input_anode, prim::kPrimBatchNorm) ||
        opt::CheckPrimitiveType(input_anode, prim::kPrimScaleFusion)) {
      auto input_cnode = input_anode->cast<CNodePtr>();
      if (input_cnode == nullptr) {
        MS_LOG(ERROR) << "input node must be cnode.";
        return false;
      }
      auto input_primitive = GetValueNode<PrimitivePtr>(input_cnode->input(0));
      if (input_primitive == nullptr) {
        MS_LOG(ERROR) << "primitive is nullptr:" << input_cnode->fullname_with_scope();
        return false;
      }
      if (input_primitive->GetAttr(lite::kTopName) != nullptr) {
        primitive->AddAttr(lite::kTopName, input_primitive->GetAttr(lite::kTopName));
      } else {
        MS_LOG(ERROR) << "input node[batch_norm or scale] 's top_name attr shouldn't be nullptr."
                      << input_cnode->fullname_with_scope();
        return false;
      }
    }
  }

  return true;
}
}  // namespace opt
}  // namespace mindspore
