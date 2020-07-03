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

#include "operator/npu/npu_conv2d.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
NPUOpConv2D::NPUOpConv2D(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {}

NPUOpConv2D::~NPUOpConv2D() {}

int NPUOpConv2D::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  geConv->set_attr_pad(ge::AttrValue::LIST_INT({orgpadH, orgpadH, orgpadW, orgpadW}));
  return RET_OK;
}

int NPUOpConv2D::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto format = inputs.front()->GetFormat();
  auto ret = ConvBase::InferShape(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int NPUOpConv2D::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int NPUOpConv2D::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  geInputs_.resize(inputs.size());
  geConv = std::make_shared<ge::op::Convolution>(name);
  auto weightConst = std::make_shared<ge::op::Const>(name + "_w");
  auto weightTensor = ConverterToNpuTensor(*inputs[1]);
#if USE_HIAI_DDK
  weightConst->set_attr_value(weightTensor);
#else
  weightConst->set_attr_value(*weightTensor.get());
#endif
  geInputs_[1] = weightConst;
  geConv->set_input_w(*weightConst);
  geConv->set_attr_kernel(ge::AttrValue::LIST_INT({kernelH, kernelW}));
  geConv->set_attr_mode(1);
  geConv->set_attr_stride(ge::AttrValue::LIST_INT({strideH, strideW}));
  geConv->set_attr_dilation(ge::AttrValue::LIST_INT({dilateH, dilateW}));
  geConv->set_attr_group(1);
  geConv->set_attr_pad(ge::AttrValue::LIST_INT({orgpadH, orgpadH, orgpadW, orgpadW}));

  if (padMode == PadMode_VALID) {
    geConv->set_attr_pad_mode(5);
  } else if (padMode == PadMode_SAME) {
    geConv->set_attr_pad_mode(6);
  } else {
    geConv->set_attr_pad_mode(0);
  }

  if (inputs.size() >= 3) {
    // Convolution Op only support bias with dimension {1, oc, 1, 1},
    auto biasConst = std::make_shared<ge::op::Const>(name + "_b");
    auto biasTensor = ConverterToNpuTensor(*inputs[2]);
    auto biasDesc = biasTensor->GetTensorDesc();
    biasDesc.SetShape(ge::Shape({1, outputChannel, 1, 1}));
    biasTensor->SetTensorDesc(biasDesc);
#if USE_HIAI_DDK
    biasConst->set_attr_value(biasTensor);
#else
    biasConst->set_attr_value(*biasTensor.get());
#endif
    geInputs_[2] = biasConst;
    geConv->set_input_b(*biasConst);
  }
  inputs[1]->ResetData();
  // TODO add act node
  return 0;
}

Unique_ptr<ge::Operator> NPUOpConv2D::GetNpuOp() { return geConv; }

void NPUOpConv2D::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  geInputs_[0] = geInputs[0];
  geConv->set_input_x(*geInputs[0]);
  return;
}
int NPUOpConv2D::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_ERROR;
}
OpBase *NPUConv2DCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto conv2Dparams = opDef.attr_as_Conv2D();
  auto activationType = conv2Dparams->activationType();
  // unsupport activation type
  if (activationType != ActivationType_NO_ACTIVATION && ConverterToNpuActMode(activationType) == -1) {
    return nullptr;
  }

  std::unique_ptr<NPUOpConv2D> op(new NPUOpConv2D(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    return nullptr;
  }

  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore conv's filter from int8 to float failed!");
      return nullptr;
    }
  }

  if (opDef.quantType() == QuantType_AwareTraining) {
    auto ret = InverseQuantization(inputs[1]);
    if (ret != RET_OK) {
      MS_LOGE("restore conv's filter from int8 to float failed!");
      return nullptr;
    }

    HWCK2KCHW<float>(inputs[1]);

    if (inputs.size() > 2) {
      auto ret = InverseQuantization(inputs[2]);
      if (ret != RET_OK) {
        MS_LOGE("restore conv's filter from int8 to float failed!");
        return nullptr;
      }
    }
  }

  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("infer shape failed");
    op.reset();
    return nullptr;
  }

  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("init failed");
    op.reset();
    return nullptr;
  }
  return op.release();
}

REG_OP(kNPU, OpT_Conv2D, NPUConv2DCreate)
}  // namespace predict_c
}  // namespace mindspore
