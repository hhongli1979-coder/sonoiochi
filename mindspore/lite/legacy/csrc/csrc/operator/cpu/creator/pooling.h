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

#ifndef MS_OP_POOLING
#define MS_OP_POOLING

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
class OpPooling : public OpBase {
 public:
  OpPooling(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
            const InnerContext *ctx, const OpDesc &desc);

  ~OpPooling() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int TfPadding(int32_t inputWidth, int32_t inputHeight, int32_t &outputWidth, int32_t &outputHeight);
  int CaffePadding(int32_t inputWidth, int32_t inputHeight, int32_t &outputWidth, int32_t &outputHeight);
  int OnnxPadding(int32_t inputWidth, int32_t inputHeight, int32_t &outputWidth, int32_t &outputHeight);

 protected:
  const OpDef *opDef;
  FmkType fmk = FmkType_TF;
  bool global;
  int32_t windowW;
  int32_t windowH;
  Format format;
  PadMode padMode;
  PoolMode poolingMode;
  RoundMode roundMode;
  int32_t padRight;
  int32_t padLeft;
  int32_t padUp;
  int32_t padDown;
  int32_t strideW;
  int32_t strideH;
};
}  // namespace predict_c
}  // namespace mindspore
#endif
