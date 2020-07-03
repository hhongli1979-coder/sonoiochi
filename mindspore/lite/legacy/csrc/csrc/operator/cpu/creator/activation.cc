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

#include "activation.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "csrc/operator/cpu/uint8/sigmoid_uint8.h"
#include "csrc/operator/cpu/uint8/hswish_uint8.h"
#include "csrc/operator/cpu/uint8/hsigmoid_uint8.h"
#include "csrc/operator/cpu/fp32/activation_fp32.h"

namespace mindspore {
namespace predict_c {
#define kActivationInputNum 1
#define kActivationInputTensorIndex 0
#define kActivationOutputTensorIndex 0

OpActivation::OpActivation(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpActivation");
  if (GetOpType(opDef) == OpT_Activation) {
    activation_type_ = opDef.attr_as_Activation()->type();
  }
}

int OpActivation::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kActivationInputNum) {
    MS_LOGE("OpActivation should has %d inputs, actual : %zu", kActivationInputNum, inputs.size());
    return RET_ERROR;
  }
  outputs[kActivationOutputTensorIndex]->SetDims(inputs[kActivationInputTensorIndex]->GetDims());
  outputs[kActivationOutputTensorIndex]->SetFormat(inputs[kActivationInputTensorIndex]->GetFormat());
  outputs[kActivationOutputTensorIndex]->SetDataType(inputs[kActivationInputTensorIndex]->GetDataType());
  return RET_OK;
}

ActivationFp32 *CreateFp32Activation(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                     const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ActivationFp32> op(new ActivationFp32(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new OpActivation fp32 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpActivation fp32 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpActivation fp32 Init Failed");
    return nullptr;
  }
  return op.release();
}

SigmoidUint8 *CreateQuantSigmoid(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                 const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<SigmoidUint8> op(new SigmoidUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new SigmoidUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("SigmoidUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("SigmoidUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

HswishUint8 *CreateQuantHswish(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<HswishUint8> op(new HswishUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new HswishUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("HswishUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("HswishUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

HsigmoidUint8 *CreateQuantHsigmoid(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<HsigmoidUint8> op(new (std::nothrow) HsigmoidUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new HswishUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("HswishUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("HswishUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *ActivationCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  auto activation_type = opDef.attr_as_Activation()->type();
  if (opDef.quantType() == QuantType_AwareTraining) {
    if (activation_type == ActivationType_SIGMOID) {
      MS_LOGD("create quant-sigmoid op.");
      auto op = CreateQuantSigmoid(inputs, outputs, opDef, ctx, desc);
      return op;
    } else if (activation_type == ActivationType_HSWISH) {
      auto op = CreateQuantHswish(inputs, outputs, opDef, ctx, desc);
      return op;
    } else if (activation_type == ActivationType_HSIGMOID) {
      auto op = CreateQuantHsigmoid(inputs, outputs, opDef, ctx, desc);
      return op;
    }
  }

  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    if (activation_type != ActivationType_SIGMOID && activation_type != ActivationType_RELU &&
        activation_type != ActivationType_RELU6 && activation_type != ActivationType_HSWISH &&
        activation_type != ActivationType_HSIGMOID) {
      MS_LOGW("Unsupport float activation type : %d for inner op", activation_type);
      return nullptr;
    }
    auto op = CreateFp32Activation(inputs, outputs, opDef, ctx, desc);
    return op;
  }
  return nullptr;
}

OpBase *ActivationTVMCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                            const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
//  auto *op = new OpActivation(inputs, outputs, opDef, ctx, desc);
//  if (op == nullptr) {
//    MS_LOGE("new OpActivation return nullptr");
//    return nullptr;
//  }
//  auto ret = op->InferShape(inputs, outputs);
//  if (ret != RET_OK) {
//    MS_LOGE("OpActivation InferShape Failed");
//    return nullptr;
//  }
//  return op;
    return nullptr;
}

REG_OP(kCPU, OpT_Activation, ActivationCreate)
REG_OP(kCPUInferShape, OpT_Activation, ActivationTVMCreate)
}  // namespace predict_c
}  // namespace mindspore
