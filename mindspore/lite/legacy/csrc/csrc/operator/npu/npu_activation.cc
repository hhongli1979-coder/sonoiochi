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

#include "operator/npu/npu_activation.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
NPUOpActivation::NPUOpActivation(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                 const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpActivation(inputs, outputs, opDef, ctx, desc) {
  if (GetOpType(opDef) == OpT_LeakyReLU) {
    activationType_ = ActivationType_LEAKY_RELU;
    auto actParams = opDef.attr_as_LeakyReLU();
    negativeSlope = actParams->negativeSlope();
  } else {
    auto actParams = opDef.attr_as_Activation();
    activationType_ = actParams->type();
  }

  name = String(opDef.name()->c_str());
  MS_LOGD("buildin ops: NPUOpActivation");
}

NPUOpActivation::NPUOpActivation(ActivationType activationType, String &name) : OpActivation() {
  activationType_ = activationType;
  this->name = name;
  MS_LOGD("buildin ops: NPUOpActivation");
}

int NPUOpActivation::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return OpActivation::InferShape(inputs, outputs);
}

int NPUOpActivation::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int NPUOpActivation::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  Unique_ptr<ge::op::Activation> actOp(new ge::op::Activation(name));

  actOp->set_attr_mode(ConverterToNpuActMode(activationType_));
  if (activationType_ == ActivationType_RELU6) {
    float coef = 6.f;
    actOp->set_attr_coef(coef);
  } else if (activationType_ == ActivationType_LEAKY_RELU) {
    actOp->set_attr_coef(negativeSlope);
  }
  // TODO: other activation type
  geAct = actOp;

  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpActivation::GetNpuOp() { return geAct; }

void NPUOpActivation::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                 const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  if (geInputs.size() == 0) {
    MS_LOGE("param invalid");
    return;
  }

  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);

  geAct->set_input_x(*geInputs[0]);
  return;
}
OpBase *NPUActivationCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                            const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  if (GetOpType(opDef) != OpT_Activation && GetOpType(opDef) != OpT_LeakyReLU) {
    return nullptr;
  }
  if (GetOpType(opDef) == OpT_Activation) {
    auto actParams = opDef.attr_as_Activation();
    auto activationType = actParams->type();
    if (ConverterToNpuActMode(activationType) == -1) {
      return nullptr;
    }
  }
  // TODO:leaky_relu
  auto *op = new (std::nothrow) NPUOpActivation(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpActivation return nullptr");
    return nullptr;
  }

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpActivation InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpActivation Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kNPU, OpT_Activation, NPUActivationCreate)
REG_OP(kNPU, OpT_LeakyReLU, NPUActivationCreate)
}  // namespace predict_c
}  // namespace mindspore