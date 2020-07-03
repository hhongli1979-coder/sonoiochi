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

#include "rsqrt.h"
#include "csrc/operator/cpu/fp32/rsqrt_fp32.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

namespace mindspore {
namespace predict_c {
OpRsqrt::OpRsqrt(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpRsqrt");
  this->name = opDef.name()->data();
}

OpBase *RsqrtCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) RsqrtFp32(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpRsqrt return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpRsqrt InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpRsqrt Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Rsqrt, RsqrtCreate)
}  // namespace predict_c
}  // namespace mindspore
