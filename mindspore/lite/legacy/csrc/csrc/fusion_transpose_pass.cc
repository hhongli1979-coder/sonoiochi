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

#include "csrc/fusion_transpose_pass.h"
namespace mindspore {
namespace predict_c {
int FusionTransposeOpPass::Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) {
//  if (subGraphDef == nullptr || graph == nullptr) {
//    MS_LOGE("param is null");
//    return RET_ERROR;
//  }
//
//  uint32_t opCount = subGraphDef->nodes()->size();
//  for (uint32_t i = 0; i < opCount; i++) {
//    auto nodeDef = subGraphDef->nodes()->GetAs<OpDef>(i);
//    auto nodeId = String(nodeDef->name()->c_str());
//    auto node = graph->GetNode(nodeId);
//    if (node == nullptr) {
//      continue;
//    }
//
//    auto ret = FusionTranposeOp(graph, node);
//    if (ret != RET_OK) {
//      return ret;
//    }
//  }
//  MS_LOGI("run FusionTranpose pass succ");
  return RET_OK;
}

//   Nchw2Nhwc,
//   Nhwc2Nchw,
int FusionTransposeOpPass::FusionTranposeOp(SubGraph *graph, Node *node) {
//  Vector<Node *> nchw2nhwcEgdes;
//  Vector<Node *> nhwc2nchwEgdes;
//  Vector<Node *> fusionNodes;
//  Vector<Node *>& allEdges = node->GetAllOutEdges();
//  for (size_t i = 0; i < allEdges.size(); i++) {
//    Node* edge = allEdges[i];
//    if (edge->Type() == "Nchw2Nhwc") {
//      nchw2nhwcEgdes.push_back(edge);
//    } else if (edge->Type() == "Nhwc2Nchw") {
//      nhwc2nchwEgdes.push_back(edge);
//    }
//  }
//  auto nchw2nhwcEgdesSize = nchw2nhwcEgdes.size();
//  auto nhwc2nchwEgdesSize = nhwc2nchwEgdes.size();
//  if (nchw2nhwcEgdesSize > 1) {
//    for (size_t i = 0; i < nchw2nhwcEgdesSize - 1; i++) {
//      for (size_t j = i + 1; j < nchw2nhwcEgdesSize; j++) {
//        auto fusionNode = graph->HorizontalFusionNode(nchw2nhwcEgdes[i], nchw2nhwcEgdes[j]);
//        if (fusionNode != nullptr) {
//          fusionNodes.push_back(fusionNode);
//        }
//      }
//    }
//  }
//
//  if (nhwc2nchwEgdesSize > 1) {
//    for (size_t i = 0; i < nhwc2nchwEgdesSize - 1; i++) {
//      for (size_t j = i + 1; j < nhwc2nchwEgdesSize; j++) {
//        auto fusionNode = graph->HorizontalFusionNode(nhwc2nchwEgdes[i], nhwc2nchwEgdes[j]);
//        if (fusionNode != nullptr) {
//          fusionNodes.push_back(fusionNode);
//        }
//      }
//    }
//  }
//
//  for (size_t i = 0; i < fusionNodes.size(); i++) {
//    Node* node = fusionNodes[i];
//    delete node;
//  }
//  fusionNodes.clear();
  return RET_OK;
}

}  // namespace predict_c
}  // namespace mindspore
