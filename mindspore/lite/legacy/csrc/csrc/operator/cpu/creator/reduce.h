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

#ifndef MS_OP_REDUCE
#define MS_OP_REDUCE

#include "csrc/op.h"
namespace mindspore {
namespace predict_c {
template <typename T>
class OpReduce : public OpBase {
 public:
  OpReduce(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpReduce() = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }
  virtual void ReduceMean(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs);
  virtual void ReduceSum(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs);
  virtual void ReduceProd(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs);
  virtual void ReduceMax(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs);
  virtual void ReduceMin(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs);
  virtual void ReduceByAxis(const Vector<mindspore::predict_c::Tensor *> &inputs,
                            const Vector<mindspore::predict_c::Tensor *> &outputs);
  Tensor *ReduceByAxisUnit(T *inputPtr, Vector<int64_t> &inputDims, int nDim, int axis);

 protected:
  static constexpr int KReduceInputNum = 1;
  bool keepDims;
  Vector<int32_t> axes;
  ReduceMode reduceMode;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_MEAN
