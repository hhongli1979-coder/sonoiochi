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

#ifndef MS_OP_RSQRT
#define MS_OP_RSQRT

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
#define kRsqrtInputNum 1
#define kRsqrtOutputNum 1
#define kFloatAccuracy 0.0000001

class OpRsqrt : public OpBase {
 public:
  OpRsqrt(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
          const InnerContext *ctx, const OpDesc &desc);

  ~OpRsqrt() override = default;

  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {return RET_ERROR;}

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

 protected:
  String name = "";
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_ADD
