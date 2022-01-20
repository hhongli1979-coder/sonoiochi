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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_BATCHNORM_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_BATCHNORM_H_

#include "src/expression/cfg.h"
#include "src/expression/net.h"
#include "inner/model_generated.h"
#include <vector>

namespace mindspore {
namespace lite {

class BatchNorm2dM : public Node {
 public:
  BatchNorm2dM(int outp, float momentum, float epsilon);
  std::vector<EXPR *> Grad(EXPR *expr) override;
  std::unique_ptr<schema::CNodeT> CreateCNode(std::vector<uint32_t> inputIndex,
                                              std::vector<uint32_t> outputIndex) override;
  void SetLearn() override;                                           
};

class BatchNorm2dGradM : public Node {
 public:
  explicit BatchNorm2dGradM(BatchNorm2dM &bn_node);
};

}  // namespace lite
}  // namespace mindspore
#endif // MINDSPORE_LITE_SRC_EXPRESSION_BATCHNORM_H_