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

#include "operator/npu/npu_permute.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
// permute 的perm参数表示format转置的方式
// {0,3,1,2} NHWC -> NCHW
// {0,2,3,1} NCHW -> NHWC
NPUOpPermute::NPUOpPermute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpPermute(inputs, outputs, opDef, ctx, desc) {
  name = String(opDef.name()->c_str());
  for (auto d : order) {
    npuOrder.push_back(d);
  }
}

int NPUOpPermute::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int NPUOpPermute::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto ret = OpPermute::InferShape(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  switch (opType) {
    case OpT_Nchw2Nhwc:
      outputs.front()->SetFormat(Format_NHWC);
      break;
    case OpT_Nhwc2Nchw:
      outputs.front()->SetFormat(Format_NCHW);
      break;
    default:
      break;
  }
  outputs.front()->SetDataType(inputs.front()->GetDataType());

  return RET_OK;
}

int NPUOpPermute::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  npuInputs.resize(inputs.size() + 1);
  npuOp = std::make_shared<ge::op::Permute>(name);
  npuOp->set_attr_order(npuOrder);
#if USE_HIAI_DDK
  auto weightConst = std::make_shared<ge::op::Const>(name + "_w");
  Unique_ptr<ge::Tensor> weightTensor = std::make_shared<ge::Tensor>();
  if (weightTensor == nullptr) {
    return RET_ERROR;
  }
  ge::TensorDesc tensorDesc(ge::Shape({1}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  weightTensor->SetTensorDesc(tensorDesc);
  float w = 1.0f;
  weightTensor->SetData((uint8_t *)&w, sizeof(float));
  weightConst->set_attr_value(weightTensor);
  npuInputs[1] = weightConst;
  npuOp->set_input_w(*weightConst);
#endif
  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpPermute::GetNpuOp() { return npuOp; }

void NPUOpPermute::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                              const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  if (geInputs.size() == 0) {
    MS_LOGE("param invalid");
    return;
  }
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  npuInputs[0] = geInputs[0];
  npuOp->set_input_x(*geInputs[0]);
  return;
}
OpBase *NPUOpPermuteCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto *op = new (std::nothrow) NPUOpPermute(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new NPUOpPermute return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("NPUOpPermute InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("NPUOpPermute Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kNPU, OpT_Permute, NPUOpPermuteCreate)
REG_OP(kNPU, OpT_Nchw2Nhwc, NPUOpPermuteCreate)
REG_OP(kNPU, OpT_Nhwc2Nchw, NPUOpPermuteCreate)
}  // namespace predict_c
}  // namespace mindspore