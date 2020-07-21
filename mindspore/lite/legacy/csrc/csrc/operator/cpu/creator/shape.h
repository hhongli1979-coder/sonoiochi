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

#ifndef MINDSPORE_PREDICT_SHAPE_H
#define MINDSPORE_PREDICT_SHAPE_H


#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"

namespace mindspore {
namespace predict_c {
#define kShapeInputNum 1
#define kShapeOutputNum 1

class OpShape : public OpBase {
 public:
  OpShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
          const InnerContext *ctx, const OpDesc &desc);

  ~OpShape() override = default;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  String name = "";
  FmkType fmk;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_SHAPE_H
