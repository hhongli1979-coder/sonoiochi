/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_OPS_OPS_EXT_H_
#define MINDSPORE_LITE_SRC_OPS_OPS_EXT_H_

#include <vector>
#include <set>
#include <cmath>
#include "schema/model_generated.h"
#include "ir/dtype/type_id.h"
#include "src/ops/ops.h"

namespace mindspore::lite {

class BiasGrad : public Primitive {
 public:
  explicit BiasGrad(schema::Primitive *primitive) : Primitive(primitive){};
  const schema::BiasGrad *GetAttribute() const { return this->primitive->value_as_BiasGrad(); }
  int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

class SoftmaxCrossEntropy : public Primitive {
 public:
  explicit SoftmaxCrossEntropy(schema::Primitive *primitive) : Primitive(primitive){};
  const schema::SoftmaxCrossEntropy *GetAttribute() const { return this->primitive->value_as_SoftmaxCrossEntropy(); }
  int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

class OptMomentum : public Primitive {
 public:
  explicit OptMomentum(schema::Primitive *primitive) : Primitive(primitive){};
  const schema::OptMomentum *GetAttribute() const { return this->primitive->value_as_OptMomentum(); }
  int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};
}  // namespace mindspore

#endif  //  MINDSPORE_LITE_SRC_OPS_OPS_EXT_H_