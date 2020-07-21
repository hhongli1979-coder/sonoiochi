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

#include "operator/npu/npu_eltwise.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
NPUOpEltwise::NPUOpEltwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpEltwise(inputs, outputs, opDef, ctx, desc) {
  name = String(opDef.name()->c_str());
}

int NPUOpEltwise::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int NPUOpEltwise::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto ret = OpEltwise::InferShape(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }

  return RET_OK;
}

int NPUOpEltwise::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  npuInputs.resize(inputs.size());
  npuOp = std::make_shared<ge::op::Eltwise>(name);
  npuOp->set_attr_mode(ConverterToNpuEltwiseMode(eltwiseMode));

  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpEltwise::GetNpuOp() { return npuOp; }

void NPUOpEltwise::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                              const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  if (geInputs.size() == 0) {
    MS_LOGE("param invalid");
    return;
  }
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  npuInputs[0] = geInputs[0];
  npuInputs[1] = geInputs[1];
  npuOp->set_input_x1(*geInputs[0]);
  npuOp->set_input_x2(*geInputs[1]);
  return;
}
OpBase *NPUOpEltwiseCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto *op = new (std::nothrow) NPUOpEltwise(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new op return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Init Failed");
    return nullptr;
  }
  return op;
}
//
REG_OP(kNPU, OpT_Eltwise, NPUOpEltwiseCreate)
}  // namespace predict_c
}  // namespace mindspore