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

#ifndef MS_OP_RESHAPE
#define MS_OP_RESHAPE

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
#define kReshapeInputNum1 1
#define kReshapeInputNum2 2
#define kReshapeOutputNum 1
#define kReshapeInputTensorIndex1 1

class OpReshape : public OpBase {
 public:
  OpReshape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
            const InnerContext *ctx, const OpDesc &desc);

  ~OpReshape() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

  int CheckInferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);

  void SetOutputAttr(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                     Vector<int64_t> &outShape);

 private:
  STATUS CalNewShape(const Tensor &inTensor, Vector<int64_t> &outShape);

 private:
  FmkType fmkType;
  Vector<int64_t> shapeList;
};
}  // namespace predict_c
}  // namespace mindspore
#endif