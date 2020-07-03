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

#ifndef PREDICT_SRC_FUSION_TRANSPOSE_PASS_H
#define PREDICT_SRC_FUSION_TRANSPOSE_PASS_H

#include "csrc/pass.h"

namespace mindspore {
namespace predict_c {
// fusion tranpose
class FusionTransposeOpPass : public GraphPass {
 public:
  FusionTransposeOpPass() = default;

  ~FusionTransposeOpPass() override = default;

  int Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) override;

 private:
  int FusionTranposeOp(SubGraph *graph, Node *node);
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_FUSION_TRANSPOSE_PASS_H
