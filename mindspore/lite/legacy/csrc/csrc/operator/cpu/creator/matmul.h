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

#ifndef MS_OP_MATMUL
#define MS_OP_MATMUL

#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
static constexpr int KMatMulInputNum = 2;
class OpMatMul : public OpBase {
 public:
  OpMatMul(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpMatMul() = default;

  virtual int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_ERROR; }
  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_ERROR; }

 protected:
  bool transposeA = false;
  bool transposeB = false;
};
}  // namespace predict_c
}  // namespace mindspore
#endif