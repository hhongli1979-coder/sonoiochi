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

#ifndef MINDSPORE_DEPTH_TO_SPACE_H
#define MINDSPORE_DEPTH_TO_SPACE_H

#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
class OpDepthToSpace : public OpBase {
 public:
  OpDepthToSpace(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc);
  ~OpDepthToSpace() override = default;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return RET_OK;
  }

 protected:
  int32_t blockSize;
  Format format;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_DEPTH_TO_SPACE_H
