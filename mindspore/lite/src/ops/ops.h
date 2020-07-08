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

#ifndef LITE_OPS_H
#define LITE_OPS_H

#include "schema/anf_ir_generated.h"

namespace mindspore::lite {
class Primitive {
 public:
  explicit Primitive(schema::Primitive *primitive) : primitive(primitive){};
  schema::PrimitiveType Type() const { return this->primitive->value_type(); }
  const void *Attribute() const { return this->primitive->value(); }

 protected:
  schema::Primitive *primitive;
};

class Conv2D : public Primitive {
 public:
  explicit Conv2D(schema::Primitive *primitive) : Primitive(primitive){};

  const schema::Conv2D *Conv2DAttribute() const { return this->primitive->value_as_Conv2D(); }
//todo
  int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_);
};
}  // namespace mindspore::lite

#endif  // LITE_OPS_H
