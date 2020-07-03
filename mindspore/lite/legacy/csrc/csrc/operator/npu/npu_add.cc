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

#include "operator/npu/npu_add.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
NPUOpAdd::NPUOpAdd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
    : OpAdd<float>(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: NPUOpAdd");
}

int NPUOpAdd::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_OK;
}

int NPUOpAdd::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  Unique_ptr<ge::op::Add> op(new ge::op::Add(name));
  geOp = op;

  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpAdd::GetNpuOp() { return geOp; }

void NPUOpAdd::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                          const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  MS_ASSERT(geInputs.size() == 2);
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  geOp->set_input_x1(*geInputs[0]);
  geOp->set_input_x2(*geInputs[1]);
  geInputs_.resize(geInputs.size());
  geInputs_[0] = geInputs[0];
  geInputs_[1] = geInputs[1];
  return;
}

OpBase *NPUAddCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto *op = new (std::nothrow) NPUOpAdd(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new NPUAdd return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("NPUAdd InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("NPUAdd Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kNPU, OpT_Add, NPUAddCreate)
}  // namespace predict_c
}  // namespace mindspore