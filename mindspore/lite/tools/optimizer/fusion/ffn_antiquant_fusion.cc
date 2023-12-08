/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "tools/optimizer/fusion/ffn_antiquant_fusion.h"
#include <vector>
#include "mindspore/core/ops/array_ops.h"
#include "ir/func_graph.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/op_name.h"
#include "ops/other_ops.h"
#include "mindspore/lite/tools/optimizer/common/gllo_utils.h"
#include "mindspore/lite/tools/converter/quantizer/quantize_util.h"

namespace mindspore {
namespace opt {
bool FFNAntiquantFusion::Run(const FuncGraphPtr &func_graph) {
  CHECK_NULL_RETURN(func_graph);
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node) || !CheckPrimitiveType(node, prim::kPrimFFN)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (Process(func_graph, cnode) != lite::RET_OK) {
      MS_LOG(ERROR) << "Do FFNAntiquantFusion failed, node name is " << node->fullname_with_scope();
      return false;
    }
  }
  return true;
}

CNodePtr FFNAntiquantFusion::NewFFNCNodeWithAntiquantFusion(const FuncGraphPtr &func_graph, const CNodePtr &ffn_cnode,
                                                            const ParameterPtr scale, const ParameterPtr offset) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(ffn_cnode);
  MS_EXCEPTION_IF_NULL(scale);
  MS_EXCEPTION_IF_NULL(offset);
  auto ffn_inputs = ffn_cnode->inputs();
  ffn_inputs.push_back(scale);
  ffn_inputs.push_back(offset);
  auto ffn_fusion_cnode = func_graph->NewCNode(ffn_inputs);
  ffn_fusion_cnode->set_fullname_with_scope(ffn_cnode->fullname_with_scope() + "-AntiQuant-Fusion");
  ffn_fusion_cnode->set_abstract(ffn_cnode->abstract()->Clone());
  return ffn_fusion_cnode;
}

int FFNAntiquantFusion::Process(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  CHECK_NULL_RETURN(func_graph);
  CHECK_NULL_RETURN(cnode);

  auto weight1_node = cnode->input(kInputIndexTwo);
  auto weight2_node = cnode->input(kInputIndexThree);
  if (!lite::quant::IsAntiQuantModeNodes(weight1_node) || !lite::quant::IsAntiQuantModeNodes(weight2_node)) {
    MS_LOG(INFO) << "There is no antiquant node on the FFN node: " << cnode->fullname_with_scope();
    return lite::RET_OK;
  }

  // Get Concat Scale & ZP
  ParameterPtr weight1_scale_node;
  ParameterPtr weight1_zp_node;
  auto ret = lite::quant::GetScaleZpFromAntiQuantModeNodes(weight1_node, &weight1_scale_node, &weight1_zp_node);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Fail to GetScaleZpFromAntiQuantModeNodes: weight1 node: " << weight1_node->fullname_with_scope();
    return RET_ERROR;
  }
  ParameterPtr weight2_scale_node;
  ParameterPtr weight2_zp_node;
  ret = lite::quant::GetScaleZpFromAntiQuantModeNodes(weight2_node, &weight2_scale_node, &weight2_zp_node);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Fail to GetScaleZpFromAntiQuantModeNodes: weight2 node: " << weight2_node->fullname_with_scope();
    return RET_ERROR;
  }
  ParameterPtr concat_scale = lite::quant::ConcatParameter(func_graph, weight1_scale_node, weight2_scale_node,
                                                           cnode->fullname_with_scope() + "_concat_scale");
  ParameterPtr concat_zp = lite::quant::ConcatParameter(func_graph, weight1_zp_node, weight2_zp_node,
                                                        cnode->fullname_with_scope() + "_concat_zp");

  // Remove weight1 & weight2 antiquant mode nodes (antiquant-> add -> mul)
  ret = lite::quant::RemoveAntiQuantModeNodes(func_graph, cnode, kIndex2);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Fail to Remove weight1 AntiQuantMode Nodes";
    return RET_ERROR;
  }

  ret = lite::quant::RemoveAntiQuantModeNodes(func_graph, cnode, kIndex3);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Fail to Remove weight2 AntiQuantMode Nodes";
    return RET_ERROR;
  }

  // Replace origin ffn nodes with ffn_fusion node
  auto ffn_fusion_cnode = NewFFNCNodeWithAntiquantFusion(func_graph, cnode, concat_scale, concat_zp);
  if (ffn_fusion_cnode == nullptr) {
    MS_LOG(ERROR) << "Fail to NewFFNCNodeWithAntiquantFusion";
    return RET_ERROR;
  }
  auto manager = Manage(func_graph);
  CHECK_NULL_RETURN(manager);
  (void)manager->Replace(cnode, ffn_fusion_cnode);

  return RET_OK;
}
}  // namespace opt
}  // namespace mindspore
