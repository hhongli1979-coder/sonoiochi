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

#ifndef MS_OP_QUANT_DTYPE_CAST_H
#define MS_OP_QUANT_DTYPE_CAST_H

#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/op_common.h"
#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
class OpQuantDTypeCast : public OpBase {
 public:
  OpQuantDTypeCast(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpQuantDTypeCast() = default;

  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return RET_OK;
  }

  int Float2UInt8Execute(int tId);

 protected:
  static const int quantDtypeCastInputNum = 1;
  static const int quantDtypeCastOutputNum = 1;
  DataType srcDType;
  DataType dstDType;
  Tensor *srcTensor;
  Tensor *dstTensor;
  size_t srcShapeSize;
  Vector<QuantArg> quantParams;
  int threadCount;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_QUANT_DTYPE_CAST_H
