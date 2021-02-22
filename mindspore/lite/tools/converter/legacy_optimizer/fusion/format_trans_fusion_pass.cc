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

#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include "tools/converter/legacy_optimizer/fusion/format_trans_fusion_pass.h"
#include "src/common/log_adapter.h"
#include "tools/common/graph_util.h"
#include "include/errorcode.h"
#include "schema/inner/model_generated.h"

namespace mindspore {
namespace {
std::vector<int> nchw2nhwc_perm = {0, 2, 3, 1};
std::vector<int> nhwc2nchw_perm = {0, 3, 1, 2};
}  // namespace
namespace lite {
#define kFormatTransMatchPathLen2 2
#define kFormatTransMatchPathLen3 3

STATUS FormatTransFusionPass::DefinePattern() {
  // nchw2nhwc + nhwc2nchw  ||  nhwc2nchw + nchw2nhwc
  {
    auto transpose1 = std::make_shared<PatternOp>();
    transpose1->id = kFormatTransTranspose1;
    transpose1->types = {PrimitiveType_Transpose};
    auto transpose2 = std::make_shared<PatternOp>();
    transpose2->id = kFormatTransTranspose2;
    transpose2->types = {PrimitiveType_Transpose};

    transpose2->left = transpose1;
    auto pattern = std::make_unique<FusionPattern>(kNc2NhAndNh2NcFusionPattern);
    if (pattern == nullptr) {
      MS_LOG(ERROR) << "new " << kNc2NhAndNh2NcFusionPattern << "failed";
      return RET_ERROR;
    }
    pattern->AddPatternOp(transpose1);
    pattern->AddPatternOp(transpose2);
    pattern->Finish();
    this->patterns.emplace_back(pattern.release());
  }
  // nhwc2nchw + QuantDtypeCast + nchw2nhwc  ||  nchw2nhwc + QuantDtypeCast + nhwc2nchw
  {
    auto transpose1 = std::make_shared<PatternOp>();
    transpose1->id = kFormatTransTranspose1;
    transpose1->types = {PrimitiveType_Transpose};
    auto passOp = std::make_shared<PatternOp>();
    passOp->id = kFormatTransPassOp;
    passOp->types = {PrimitiveType_QuantDTypeCast};
    auto transpose2 = std::make_shared<PatternOp>();
    transpose2->id = kFormatTransTranspose2;
    transpose2->types = {PrimitiveType_Transpose};

    passOp->left = transpose2;
    transpose1->left = passOp;
    auto pattern = std::make_unique<FusionPattern>(kNh2NcAndNc2NhPassFusionPattern);
    if (pattern == nullptr) {
      MS_LOG(ERROR) << "new " << kNh2NcAndNc2NhPassFusionPattern << " failed";
      return RET_ERROR;
    }
    pattern->AddPatternOp(transpose1);
    pattern->AddPatternOp(passOp);
    pattern->AddPatternOp(transpose2);
    pattern->Finish();
    this->patterns.emplace_back(pattern.release());
  }
  // transpose + reshape + transpose + reshape + transpose
  {
    auto transpose1 = std::make_shared<PatternOp>();
    transpose1->id = kTransposeReshapeTranspose1;
    transpose1->types = {PrimitiveType_Transpose};
    auto reshape1 = std::make_shared<PatternOp>();
    reshape1->id = kTransposeReshapeReshape1;
    reshape1->types = {PrimitiveType_Reshape};
    auto transpose2 = std::make_shared<PatternOp>();
    transpose2->id = kTransposeReshapeTranspose2;
    transpose2->types = {PrimitiveType_Transpose};
    auto reshape2 = std::make_shared<PatternOp>();
    reshape2->id = kTransposeReshapeReshape2;
    reshape2->types = {PrimitiveType_Reshape};
    auto transpose3 = std::make_shared<PatternOp>();
    transpose3->id = kTransposeReshapeTranspose3;
    transpose3->types = {PrimitiveType_Transpose};

    transpose3->left = reshape2;
    reshape2->left = transpose2;
    transpose2->left = reshape1;
    reshape1->left = transpose1;
    auto pattern = std::make_unique<FusionPattern>(kTransposeReshapeFusionPattern);
    if (pattern == nullptr) {
      MS_LOG(ERROR) << "new " << kTransposeReshapeFusionPattern << " failed";
      return RET_ERROR;
    }
    pattern->AddPatternOp(transpose1);
    pattern->AddPatternOp(reshape1);
    pattern->AddPatternOp(transpose2);
    pattern->AddPatternOp(reshape2);
    pattern->AddPatternOp(transpose3);
    pattern->Finish();
    this->patterns.emplace_back(pattern.release());
  }
  return RET_OK;
}

STATUS FormatTransFusionPass::Run(schema::MetaGraphT *graph) { return FusionPass::Run(graph); }

STATUS FormatTransFusionPass::TransposeReshapeFusion(
  schema::MetaGraphT *graph, std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) {
  MS_ASSERT(graph != nullptr);
  std::shared_ptr<Path> transpose1_path = matchedPath[kTransposeReshapeTranspose1];
  std::shared_ptr<Path> reshape1_path = matchedPath[kTransposeReshapeReshape1];
  std::shared_ptr<Path> transpose2_path = matchedPath[kTransposeReshapeTranspose2];
  std::shared_ptr<Path> reshape2_path = matchedPath[kTransposeReshapeReshape2];
  std::shared_ptr<Path> transpose3_path = matchedPath[kTransposeReshapeTranspose3];
  if (transpose1_path == nullptr || reshape1_path == nullptr || transpose2_path == nullptr ||
      reshape2_path == nullptr || transpose3_path == nullptr) {
    MS_LOG(ERROR) << "node in pattern is failed to get";
    return RET_ERROR;
  }
  auto transpose1 = graph->nodes.at(transpose1_path->nodeIdx).get();
  auto reshape1 = graph->nodes.at(reshape1_path->nodeIdx).get();
  auto transpose2 = graph->nodes.at(transpose2_path->nodeIdx).get();
  auto reshape2 = graph->nodes.at(reshape2_path->nodeIdx).get();
  auto transpose3 = graph->nodes.at(transpose3_path->nodeIdx).get();
  MS_ASSERT(transpose1 != nullptr);
  MS_ASSERT(reshape1 != nullptr);
  MS_ASSERT(transpose2 != nullptr);
  MS_ASSERT(reshape2 != nullptr);
  MS_ASSERT(transpose3 != nullptr);
  auto transpose1_prim = transpose1->primitive->value.AsTranspose();
  auto reshape1_prim = reshape1->primitive->value.AsReshape();
  auto transpose2_prim = transpose2->primitive->value.AsTranspose();
  auto reshape2_prim = reshape2->primitive->value.AsReshape();
  auto transpose3_prim = transpose3->primitive->value.AsTranspose();
  MS_ASSERT(transpose1_prim != nullptr);
  MS_ASSERT(reshape1_prim != nullptr);
  MS_ASSERT(transpose2_prim != nullptr);
  MS_ASSERT(reshape2_prim != nullptr);
  MS_ASSERT(transpose3_prim != nullptr);
  if (transpose1_prim->perm != std::vector<int32_t>{0, 3, 1, 2} ||
      transpose2_prim->perm != std::vector<int32_t>{0, 2, 1, 3, 4} ||
      transpose3_prim->perm != std::vector<int32_t>{0, 2, 3, 1}) {
    MS_LOG(DEBUG) << "not special case1 pattern";
    return RET_OK;
  }
  if (reshape1->inputIndex.size() != 2 || reshape1->inputIndex[1] >= graph->allTensors.size() ||
      reshape2->inputIndex.size() != 2 || reshape2->inputIndex[1] >= graph->allTensors.size()) {
    MS_LOG(DEBUG) << "not special case1 pattern";
    return RET_OK;
  }
  if (graph->allTensors[reshape1->inputIndex[1]]->dataType != kNumberTypeInt32 ||
      graph->allTensors[reshape2->inputIndex[1]]->dataType != kNumberTypeInt32) {
    MS_LOG(DEBUG) << "not special case1 pattern";
    return RET_OK;
  }
  auto shape1_data = reinterpret_cast<int32_t *>(graph->allTensors[reshape1->inputIndex[1]]->data.data());
  auto shape1_dims = graph->allTensors[reshape1->inputIndex[1]]->dims;
  auto shape2_data = reinterpret_cast<int32_t *>(graph->allTensors[reshape2->inputIndex[1]]->data.data());
  auto shape2_dims = graph->allTensors[reshape2->inputIndex[1]]->dims;
  if (!(shape1_dims.size() == 1 && shape1_dims[0] == 5 && shape2_dims.size() == 1 && shape2_dims[0] == 4)) {
    MS_LOG(DEBUG) << "not special case1 pattern";
    return RET_OK;
  }
  if (shape1_data[0] != shape2_data[0] || (shape1_data[1] * shape1_data[2] != shape2_data[1] && shape2_data[1] != -1) ||
      shape1_data[3] != shape2_data[2] || shape1_data[4] != shape2_data[3]) {
    MS_LOG(DEBUG) << "not special case1 pattern";
    return RET_OK;
  }
  auto status = IsolateOneWayNode(graph, transpose1_path->nodeIdx);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "IsolateOneWayNode failed, node: " << transpose1_path->nodeIdx << ", error: " << status;
    return status;
  }
  status = IsolateOneWayNode(graph, transpose3_path->nodeIdx);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "IsolateOneWayNode failed, node: " << transpose3_path->nodeIdx << ", error: " << status;
    return status;
  }
  std::vector<int32_t> new_shape1{shape1_data[0], shape1_data[3], shape1_data[4], shape1_data[1], shape1_data[2]};
  std::copy(new_shape1.data(), new_shape1.data() + 5, shape1_data);
  std::vector<int64_t> new_shape2{shape2_data[0], shape2_data[2], shape2_data[3], shape2_data[1]};
  std::copy(new_shape2.data(), new_shape2.data() + 4, shape2_data);
  transpose2_prim->perm = std::vector<int32_t>{0, 1, 2, 4, 3};
  reshape1_prim->format = schema::Format_NHWC;
  reshape2_prim->format = schema::Format_NHWC;
  auto tensor1 = graph->allTensors[transpose1->inputIndex[0]].get();
  auto tensor2 = graph->allTensors[transpose2->inputIndex[0]].get();
  auto tensor3 = graph->allTensors[reshape2->inputIndex[0]].get();
  auto tensor4 = graph->allTensors[transpose3->inputIndex[0]].get();
  MS_ASSERT(tensor1 != nullptr);
  MS_ASSERT(tensor2 != nullptr);
  MS_ASSERT(tensor3 != nullptr);
  MS_ASSERT(tensor4 != nullptr);
  tensor1->format = schema::Format_NHWC;
  tensor2->format = schema::Format_NHWC;
  tensor3->format = schema::Format_NHWC;
  tensor4->format = schema::Format_NHWC;
  MS_LOG(INFO) << kTransposeReshapeFusionPattern << " fusion success";
  return RET_OK;
}

STATUS FormatTransFusionPass::DoFusion(schema::MetaGraphT *graph, const std::string &patternName,
                                       std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) {
  MS_ASSERT(graph != nullptr);
  if (matchedPath.size() == 5 && patternName == kTransposeReshapeFusionPattern) {
    return TransposeReshapeFusion(graph, matchedPath);
  }
  if (matchedPath.size() != kFormatTransMatchPathLen2 && matchedPath.size() != kFormatTransMatchPathLen3) {
    MS_LOG(ERROR) << "schema::Format-Transform-Fusion should have " << kFormatTransMatchPathLen2 << " or "
                  << kFormatTransMatchPathLen3 << " NodeIndex in matchedPair";
    return RET_PARAM_INVALID;
  }

  std::shared_ptr<Path> srcPath = matchedPath[kFormatTransTranspose1];
  std::shared_ptr<Path> dstPath = matchedPath[kFormatTransTranspose2];
  if (srcPath == nullptr || dstPath == nullptr) {
    MS_LOG(ERROR) << "srcPath or dstPath is failed to get";
    return RET_ERROR;
  }
  auto srcNode = graph->nodes.at(srcPath->nodeIdx).get();
  auto dstNode = graph->nodes.at(dstPath->nodeIdx).get();
  MS_ASSERT(srcNode != nullptr);
  MS_ASSERT(dstNode != nullptr);
  MS_ASSERT(srcNode->primitive->value.AsTranspose() != nullptr);
  bool isNc2NhAndNh2Nc = srcNode->primitive->value.AsTranspose()->perm == nchw2nhwc_perm &&
                         dstNode->primitive->value.AsTranspose()->perm == nhwc2nchw_perm;
  bool isNh2NcAndNc2Nh = srcNode->primitive->value.AsTranspose()->perm == nhwc2nchw_perm &&
                         dstNode->primitive->value.AsTranspose()->perm == nchw2nhwc_perm;
  if (isNc2NhAndNh2Nc || isNh2NcAndNc2Nh) {
    auto status = IsolateOneWayNode(graph, srcPath->nodeIdx);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "IsolateOneWayNode failed, node: " << srcNode->name << ", error: " << status;
      return status;
    }
    status = IsolateOneWayNode(graph, dstPath->nodeIdx);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "IsolateOneWayNode failed, node: " << dstNode->name << ", error: " << status;
      return status;
    }
  }
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
