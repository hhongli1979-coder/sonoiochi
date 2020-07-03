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

#ifndef MINDSPORE_SPACE_TO_DEPTH_H
#define MINDSPORE_SPACE_TO_DEPTH_H

#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
class OpSpaceToDepth : public OpBase {
 public:
  OpSpaceToDepth(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpSpaceToDepth() = default;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return RET_ERROR;
  }
  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return RET_OK;
  }

 protected:
  int32_t blockSize;
  Format format;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_SPACE_TO_DEPTH_H
