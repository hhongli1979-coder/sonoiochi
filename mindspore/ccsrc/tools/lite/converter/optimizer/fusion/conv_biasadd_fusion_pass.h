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

#ifndef MINDSPORE_PREDICT_CONV_BIASADD_FUSION_PASS_H
#define MINDSPORE_PREDICT_CONV_BIASADD_FUSION_PASS_H

#include "fusion_pass.h"

namespace mindspore {
namespace predict {
class ConvBiasAddFusionPass : public FusionPass {
 public:
  ConvBiasAddFusionPass() = default;

  ~ConvBiasAddFusionPass() override;

  STATUS DefinePattern() override;

  STATUS DoFusion(GraphDefT *graph, std::string patternName,
                  std::unordered_map<std::string, std::shared_ptr<Path>> &matchedPath) override;

  STATUS Run(GraphDefT *graph) override;

 protected:
  // gen this->newBiasTensor if conv has no bias before
  STATUS GenConvBiasTensor(std::shared_ptr<Path> convPath, std::shared_ptr<Path> dstPath, SubGraphDefT *subGraph);

 protected:
  float *newBiasData = nullptr;
  std::unique_ptr<TensorDefT> newBiasTensor = nullptr;
};
}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_CONV_BIASADD_FUSION_PASS_H
