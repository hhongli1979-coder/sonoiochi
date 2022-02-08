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

#ifndef MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
#define MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_

#include <vector>
#include <string>
#include "include/api/cfg.h"
#include "src/expression/net.h"
#include "inner/model_generated.h"

namespace mindspore {
namespace lite {

class InputM : public Node {
 public:
  InputM(const schema::Tensor *tensor);
  InputM(const std::vector<int> &dims, TypeId data_type = kNumberTypeFloat32, int fmt=NHWC);
  Param *data() override { return &data_; }

 private:
  void SetUp(const std::vector<int> &dims, TypeId data_type, int fmt);
  Param data_;
};
namespace NN {
Node *Input(const std::vector<int> dims, TypeId data_type, int fmt);
}

}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXPRESSION_OPS_H_
