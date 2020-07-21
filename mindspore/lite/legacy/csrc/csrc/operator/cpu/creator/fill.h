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

#ifndef PREDICT_SRC_OPERATOR_CPU_CREATOR_FILL_H_
#define PREDICT_SRC_OPERATOR_CPU_CREATOR_FILL_H_


#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
template <typename T>
class OpFill : public OpBase {
 public:
  OpFill(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
         const InnerContext *ctx, const OpDesc &desc) {
    MS_LOGD("buildin ops: OpFill");
    auto flatDims = opDef.attr_as_Fill()->dims();
    for (auto dim : *flatDims) {
      dims.push_back(dim);
    }
  };

  ~OpFill() override = default;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; };
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  Vector<int32_t> dims;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_FILL_H_
