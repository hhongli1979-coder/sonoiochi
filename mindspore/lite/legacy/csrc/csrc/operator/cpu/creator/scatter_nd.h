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

#ifndef PREDICT_SRC_OPERATOR_CPU_CREATOR_SCATTER_ND_H_
#define PREDICT_SRC_OPERATOR_CPU_CREATOR_SCATTER_ND_H_

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
class OpScatterND : public OpBase {
 public:
  OpScatterND(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
              const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpScatterND() = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  template <typename T>
  int ScatterNDRun(const Vector<mindspore::predict_c::Tensor *> &inputs,
                   const Vector<mindspore::predict_c::Tensor *> &outputs);
  template <typename T>
  int CalOutputShape(const Tensor *shapeTensor);
  int CheckShape(const Tensor *indicesTensor, const Tensor *inTensor);

  int kScatterNDInputNum = 3;
  int kIndicesIndex = 0;
  int kUpdatesIndex = 1;
  int kShapeIndex = 2;
  size_t inputStride;
  Vector<int64_t> outputStride;
  Vector<int64_t> shape;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_SCATTER_ND_H_
