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

#ifndef MINDSPORE_PREDICT_BATCHNORM_FOLD_FUSION_PASS_H
#define MINDSPORE_PREDICT_BATCHNORM_FOLD_FUSION_PASS_H

#include "fusion_pass.h"

namespace mindspore {
namespace predict {
// input = input
// weight = SimQuantPerChannel(weight * gamma / sigma)
// bias = beta - gamma * mi / sigma
// MulFold: gamma sigma
// BatchNormFold: mi sigma
// AddFold: gamma beta mi sigma
class BatchNormFoldFusionPass : public FusionPass {
 public:
  BatchNormFoldFusionPass() = default;

  ~BatchNormFoldFusionPass() override;

  STATUS DefinePattern() override;

  STATUS DoFusion(GraphDefT *graph, std::string patternName,
                  std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) override;

  STATUS Run(GraphDefT *graph) override;

 protected:
  STATUS FindNodes(GraphDefT *graph, std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath);
  STATUS CheckPath(GraphDefT *graph, std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath);
  STATUS FindTensors();
  STATUS GenNewWeightTensor();
  STATUS GenNewBiasTensor();
  STATUS IsolateNodes(GraphDefT *graph, std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath);
  void UpdateConvWeights();
  STATUS DeleteConstTensors();

 protected:
  SubGraphDefT *subGraph = nullptr;
  OpDefT *preConv = nullptr;
  OpDefT *bnFold = nullptr;
  OpDefT *mulFold = nullptr;
  OpDefT *fakeNode = nullptr;
  OpDefT *convNode = nullptr;
  OpDefT *addFold = nullptr;
  TensorDefT *muTensor = nullptr;
  TensorDefT *sigmaTensor = nullptr;
  TensorDefT *gammaTensor = nullptr;
  TensorDefT *betaTensor = nullptr;
  TensorDefT *oldWeightTensor = nullptr;
  int32_t channelOut = 0;

  std::unique_ptr<TensorDefT> newWeightTensor = nullptr;
  std::unique_ptr<TensorDefT> newBiasTensor = nullptr;

  std::string inputOpName = "Input";
  std::string convPatternOpName1 = "Convolution1";
  std::string bnFoldOpName = "BatchNormFold";
  std::string mulFoldOpName = "MulFold";
  std::string fakeQuantOpName = "FakeQuant";
  std::string convPatternOpName2 = "Convolution2";
  std::string addFoldOpName = "AddFold";
  std::string withPrePatternName = "BNFoldFusionWithPre";
  std::string noPrePatternName = "BNFoldFusionNoPre";
};
}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_BATCHNORM_FOLD_FUSION_PASS_H
