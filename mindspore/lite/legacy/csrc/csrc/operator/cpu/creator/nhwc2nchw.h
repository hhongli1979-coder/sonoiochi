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

#ifndef PREDICT_SRC_OPERATOR_CPU_X86_NHWC2NCHW_H_
#define PREDICT_SRC_OPERATOR_CPU_X86_NHWC2NCHW_H_

#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/op_common.h"

namespace mindspore {
namespace predict_c {
class Nhwc2NchwFloat32 : public OpBase {
 public:
  Nhwc2NchwFloat32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
      : OpBase(inputs, outputs, &opDef, ctx) {
    MS_LOGD("buildin ops: Nhwc2NchwFloat32");
    MS_ASSERT(inputs.size() == 1);
    MS_ASSERT(outputs.size() == 1);
    this->dataType = inputs.front()->GetDataType();
    threadNum = ctx->threadNum;
  };

  ~Nhwc2NchwFloat32() override = default;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  DataType GetExecuteDataType();

  STATUS ConvertNhwcToNc4hw4(DataType dataType, int tid);
  template <typename T>
  void ConvertNhwcToNchw(int tid) {
    MS_ASSERT(srcData != nullptr);
    MS_ASSERT(dstData != nullptr);
    Nhwc2Nchw<T, T>(static_cast<const T *>(srcData), static_cast<T *>(dstData), area, n, c, tid, threadNum);
  }

 private:
  int64_t n;
  int64_t c;
  int64_t h;
  int64_t w;
  int64_t area;
  int threadNum;
  void *srcData = nullptr;
  void *dstData = nullptr;
  DataType dataType;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_X86_NHWC2NCHW_H_
