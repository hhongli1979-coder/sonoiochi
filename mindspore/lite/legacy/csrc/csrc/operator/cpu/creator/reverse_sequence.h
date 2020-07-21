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

#ifndef MINDSPORE_REVERSE_SEQUENCE_H
#define MINDSPORE_REVERSE_SEQUENCE_H

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
class OpReverseSequence : public OpBase {
 public:
  OpReverseSequence(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpReverseSequence() = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  int GetSeqLength(const Tensor *input1, int32_t limit, int num);

  template <typename T>
  int ReverseSequenceRun(const Tensor *input, const Tensor *output);

  static constexpr int kReverseSequenceInputNum = 2;
  int32_t seqAxis;
  int32_t batchAxis;
  Vector<int32_t> seqLengths;

  int area;
  int outerCount;
  int outerStride;
  int innerCount;
  int innerStride;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MINDSPORE_REVERSE_SEQUENCE_H
