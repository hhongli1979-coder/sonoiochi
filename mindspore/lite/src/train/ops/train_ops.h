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

#ifndef MINDSPORE_LITE_SRC_TRAIN_OPS_TRAIN_OPS_H_
#define MINDSPORE_LITE_SRC_TRAIN_OPS_TRAIN_OPS_H_

#include <vector>
#include <set>
#include <cmath>
#include "schema/model_generated.h"
#include "src/ops/ops.h"

namespace mindspore {
namespace lite::tensor {
class Tensor;
}
namespace lite {

class SoftmaxCrossEntropy : public Primitive {
 public:
  explicit SoftmaxCrossEntropy(schema::Primitive *primitive) : Primitive(primitive) {}
  int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) override;
  const schema::SoftmaxCrossEntropy *GetAttribute() const { return this->primitive->value_as_SoftmaxCrossEntropy(); }
};

class BiasGrad : public Arithmetic {
 public:
  explicit BiasGrad(schema::Primitive *primitive) : Arithmetic(primitive) {}
  int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) override;
  const schema::BiasGrad *GetAttribute() const { return this->primitive->value_as_BiasGrad(); }
};

class ApplyMomentum : public Primitive {
 public:
  explicit ApplyMomentum(schema::Primitive *primitive) : Primitive(primitive) {}
  const schema::ApplyMomentum *GetAttribute() const { return this->primitive->value_as_ApplyMomentum(); }
  int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};


class ReshapeGrad : public Primitive {
 public:
  explicit ReshapeGrad(schema::Primitive *primitive) : Primitive(primitive) {}
  const schema::Flatten *GetAttribute() const { return this->primitive->value_as_Flatten(); }
  int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

class ActivationGrad : public Primitive {
 public:
  explicit ActivationGrad(schema::Primitive *primitive) : Primitive(primitive) {}
  const schema::ActivationGrad *GetAttribute() const { return this->primitive->value_as_ActivationGrad(); }
  // int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

class TupleGetItem : public Primitive {
 public:
  explicit TupleGetItem(schema::Primitive *primitive) : Primitive(primitive) {}
  const schema::TupleGetItem *GetAttribute() const { return this->primitive->value_as_TupleGetItem(); }
  // int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

class Depend : public Primitive {
 public:
  explicit Depend(schema::Primitive *primitive) : Primitive(primitive) {}
  const schema::Depend *GetAttribute() const { return this->primitive->value_as_Depend(); }
  // int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

class MakeTuple : public Primitive {
 public:
  explicit MakeTuple(schema::Primitive *primitive) : Primitive(primitive) {}
  const schema::make_tuple *GetAttribute() const { return this->primitive->value_as_make_tuple(); }
  // int InferShape(std::vector<tensor::Tensor *> inputs, std::vector<tensor::Tensor *> outputs) override;
};

}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_TRAIN_OPS_TRAIN_OPS_H_
