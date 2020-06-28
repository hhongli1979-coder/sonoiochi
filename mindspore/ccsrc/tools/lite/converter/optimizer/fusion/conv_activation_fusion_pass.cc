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

#include "conv_activation_fusion_pass.h"
#include "utils/log_adapter.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"
#include "converter/common/graph_util.h"
#include "common/op_utils.h"

namespace mindspore {
namespace predict {
#define CONV_ACTIVATION_MATCH_PATH_LEN 2

STATUS ConvActivationFusionPass::DefinePattern() {
  auto convOp = std::make_shared<PatternOp>();
  convOp->id = kConvName;
  convOp->types = {OpT_Conv2D, OpT_DepthwiseConv2D};
  auto actOp = std::make_shared<PatternOp>();
  actOp->id = ACTIVATION_NAME;
  actOp->types = {OpT_Activation};
  actOp->left = convOp;

  std::unique_ptr<FusionPattern> fusionPattern(new (std::nothrow) FusionPattern("ConvActivationFusion"));
  if (fusionPattern == nullptr) {
    MS_LOGE("new fusionPattern failde");
    return RET_ERROR;
  }
  fusionPattern->AddPatternOp(convOp);
  fusionPattern->AddPatternOp(actOp);
  fusionPattern->Finish();

  this->patterns.emplace_back(fusionPattern.release());

  return RET_OK;
}

// 1. change attr of conv
// 2. delete Activation node
STATUS ConvActivationFusionPass::DoFusion(GraphDefT *graph, std::string patternName,
                                          std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) {
  MS_ASSERT(graph != nullptr);
  if (matchedPath.size() != CONV_ACTIVATION_MATCH_PATH_LEN) {
    MS_LOGE("Conv-Activation-Fusion should have two NodeIndex in matchedPair");
    return RET_PARAM_INVALID;
  }

  auto convPath = matchedPath[kConvName];
  auto actPath = matchedPath[ACTIVATION_NAME];
  auto subGraph = graph->subgraphs.at(convPath->subGraphIdx).get();
  auto &convNode = subGraph->nodes.at(convPath->nodeIdx);
  auto &actNode = subGraph->nodes.at(actPath->nodeIdx);

  // TODO if combine conv_relu_fusion and conv_relu6_fusion to conv_activation_fusion
  if (actNode->attr.AsActivation()->type != this->activationType) {
    return RET_NO_CHANGE;
  }

  if (GetOpType(*convNode) == OpT_Conv2D) {
    convNode->attr.AsConv2D()->activationType = this->activationType;
  } else if (GetOpType(*convNode) == OpT_DepthwiseConv2D) {
    convNode->attr.AsDepthwiseConv2D()->activationType = this->activationType;
  } else {
    MS_LOGE("Unsupported opType, %d", GetOpType(*convNode));
    return RET_ERROR;
  }

  // remove activation node
  MergeNodeAttrFromPost(convNode, actNode);
  auto status = IsolateOneWayNode(subGraph, actPath->nodeIdx);
  if (status != RET_OK) {
    MS_LOGE("IsolateOneWayNode failed, subGraph: %zu, node: %zu, error: %d", actPath->subGraphIdx, actPath->nodeIdx,
            status);
    return status;
  }

  return RET_OK;
}

STATUS ConvActivationFusionPass::Run(GraphDefT *graph) {
  SetActivationType();
  return FusionPass::Run(graph);
}

}  // namespace predict
}  // namespace mindspore
