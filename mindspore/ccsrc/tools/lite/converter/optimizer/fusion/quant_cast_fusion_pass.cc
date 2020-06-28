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

#include "quant_cast_fusion_pass.h"
#include "utils/log_adapter.h"
#include "securec/include/securec.h"
#include "utils/log_adapter.h"
#include "converter/common/graph_util.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"

namespace mindspore {
namespace predict {
#define kQuantCastMatchPathLen2 2
#define kQuantCastMatchPathLen3 3

STATUS QuantCastFusionPass::Run(GraphDefT *graph) { return FusionPass::Run(graph); }

STATUS QuantCastFusionPass::DoFusion(GraphDefT *graph, std::string patternName,
                                     std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) {
  MS_ASSERT(graph != nullptr);
  if (matchedPath.size() != kQuantCastMatchPathLen2 && matchedPath.size() != kQuantCastMatchPathLen3) {
    MS_LOGE("QuantDtypeCastFusion should have %d or %d NodeIndex in matchedPair", kQuantCastMatchPathLen2,
            kQuantCastMatchPathLen3);
    return RET_PARAM_INVALID;
  }

  auto srcPath = matchedPath[kQuantCastSrcOp];
  MS_ASSERT(srcPath != nullptr);
  auto dstPath = matchedPath[kQuantCastDstOp];
  MS_ASSERT(dstPath != nullptr);
  auto subGraph = graph->subgraphs.at(srcPath->subGraphIdx).get();
  MS_ASSERT(subGraph != nullptr);
  auto srcNode = subGraph->nodes.at(srcPath->nodeIdx).get();
  MS_ASSERT(srcNode != nullptr);
  auto dstNode = subGraph->nodes.at(dstPath->nodeIdx).get();
  MS_ASSERT(dstNode != nullptr);

  // todo check
  if (srcNode->inputIndex.empty() && srcNode->outputIndex.empty()) {
    MS_LOGD("srcNode %s has been removed", srcNode->name.c_str());
    return RET_NO_CHANGE;
  }
  if (dstNode->inputIndex.empty() && dstNode->outputIndex.empty()) {
    MS_LOGD("dstNode %s has been removed", dstNode->name.c_str());
    return RET_NO_CHANGE;
  }

  auto srcAttr = srcNode->attr.AsQuantDTypeCast();
  auto dstAttr = dstNode->attr.AsQuantDTypeCast();
  MS_ASSERT(srcAttr != nullptr);
  MS_ASSERT(dstAttr != nullptr);
  if (srcAttr->dstT != dstAttr->srcT || srcAttr->srcT != dstAttr->dstT) {
    MS_LOGE("srcNode and dstNode can not been fused");
    return RET_ERROR;
  }

  auto status = IsolateOneWayNode(subGraph, srcPath->nodeIdx);
  if (status != RET_OK) {
    MS_LOGE("IsolateOneWayNode failed, subGraph: %zu, node: %s, error: %d", srcPath->subGraphIdx, srcNode->name.c_str(),
            status);
    return status;
  }

  status = IsolateOneWayNode(subGraph, dstPath->nodeIdx);
  if (status != RET_OK) {
    MS_LOGE("IsolateOneWayNode failed, subGraph: %zu, node: %s, error: %d", dstPath->subGraphIdx, dstNode->name.c_str(),
            status);
    return status;
  }

  return RET_OK;
}

STATUS QuantCastFusionPass::DefinePattern() {
  // quantCast + quantCast
  {
    auto srcOp = std::make_shared<PatternOp>();
    srcOp->id = kQuantCastSrcOp;
    srcOp->types = {OpT_QuantDTypeCast};
    auto dstOp = std::make_shared<PatternOp>();
    dstOp->id = kQuantCastDstOp;
    dstOp->types = {OpT_QuantDTypeCast};
    dstOp->left = srcOp;

    std::unique_ptr<FusionPattern> fusionPattern(new (std::nothrow) FusionPattern(kQuantCastFusionPattern));
    if (fusionPattern == nullptr) {
      MS_LOGE("new fusionPattern failde");
      return RET_ERROR;
    }
    fusionPattern->AddPatternOp(srcOp);
    fusionPattern->AddPatternOp(dstOp);
    fusionPattern->Finish();

    this->patterns.emplace_back(fusionPattern.release());
  }
  // quantCast + formatTrans + quantCast
  {
    auto srcOp = std::make_shared<PatternOp>();
    srcOp->id = kQuantCastSrcOp;
    srcOp->types = {OpT_QuantDTypeCast};
    auto formatOp = std::make_shared<PatternOp>();
    formatOp->id = kFormatTransOp;
    formatOp->types = {OpT_Nhwc2Nchw, OpT_Nchw2Nhwc};
    formatOp->left = srcOp;
    auto dstOp = std::make_shared<PatternOp>();
    dstOp->id = kQuantCastDstOp;
    dstOp->types = {OpT_QuantDTypeCast};
    dstOp->left = formatOp;

    std::unique_ptr<FusionPattern> fusionPattern(new (std::nothrow) FusionPattern(kQuantCastPassFusionPattern));
    if (fusionPattern == nullptr) {
      MS_LOGE("new fusionPattern failde");
      return RET_ERROR;
    }
    fusionPattern->AddPatternOp(srcOp);
    fusionPattern->AddPatternOp(formatOp);
    fusionPattern->AddPatternOp(dstOp);
    fusionPattern->Finish();

    this->patterns.emplace_back(fusionPattern.release());
  }
  return RET_OK;
}
}  // namespace predict
}  // namespace mindspore