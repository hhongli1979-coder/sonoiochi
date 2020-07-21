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

#include "operator/npu/npu_convolution_depthwise.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
NPUDepthwiseConv2D::NPUDepthwiseConv2D(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                       const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {}

NPUDepthwiseConv2D::~NPUDepthwiseConv2D() {}

int NPUDepthwiseConv2D::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  geConvDep->set_attr_pad(ge::AttrValue::LIST_INT({orgpadH, orgpadH, orgpadW, orgpadW}));
  return RET_OK;
}

int NPUDepthwiseConv2D::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto format = inputs.front()->GetFormat();
  auto ret = ConvBase::InferShape(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int NPUDepthwiseConv2D::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int NPUDepthwiseConv2D::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() > 2) {
    hasBias = true;
  }

  geInputs_.resize(inputs.size());
  geConvDep = std::make_shared<ge::op::ConvolutionDepthwise>(name);
  auto weightConst = std::make_shared<ge::op::Const>(name + "_w");
  auto weightTensor = ConverterToNpuTensor(*inputs[1]);
#if USE_HIAI_DDK
  weightConst->set_attr_value(weightTensor);
#else
  weightConst->set_attr_value(*weightTensor.get());
#endif
  geInputs_[1] = weightConst;
  geConvDep->set_input_filter(*weightConst);

  geConvDep->set_attr_kernel(ge::AttrValue::LIST_INT({kernelH, kernelW}));
  geConvDep->set_attr_mode(1);
  geConvDep->set_attr_stride(ge::AttrValue::LIST_INT({strideH, strideW}));
  geConvDep->set_attr_dilation(ge::AttrValue::LIST_INT({dilateH, dilateW}));
  geConvDep->set_attr_group(1);
  geConvDep->set_attr_pad(ge::AttrValue::LIST_INT({orgpadH, orgpadH, orgpadW, orgpadW}));

  // algo type: 0: matrix gemm algo, 1: Winograd Transform algo, 2: accumulate in L0c with FP32.
  geConvDep->set_attr_algo(0);
  geConvDep->set_attr_format(0);

  if (padMode == PadMode_VALID) {
    geConvDep->set_attr_pad_mode(5);
  } else if (padMode == PadMode_SAME) {
    geConvDep->set_attr_pad_mode(6);
  } else {
    geConvDep->set_attr_pad_mode(5);
  }
  outOp = geConvDep;
  if (hasBias) {
    geBiasAdd = std::make_shared<ge::op::BiasAdd>(name + "_bias");
    // <Input> x
    geBiasAdd->set_input_x(*outOp);
    // <Input> bias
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
    geBiasAdd->set_input_bias(*biasConst);
    outOp = geBiasAdd;
  }
  if (ConverterToNpuActMode(activationType) != -1) {
    Unique_ptr<ge::op::Activation> actOp(new ge::op::Activation(name + "_act"));
    actOp->set_input_x(*outOp);
    actOp->set_attr_mode(ConverterToNpuActMode(activationType));
    if (activationType == ActivationType_RELU6) {
      float coef = 6.f;
      actOp->set_attr_coef(coef);
    }
    geAct = actOp;
    outOp = geAct;
  }
  inputs[1]->ResetData();

  return 0;
}

Unique_ptr<ge::Operator> NPUDepthwiseConv2D::GetNpuOp() { return outOp; }

void NPUDepthwiseConv2D::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                    const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  geInputs_[0] = geInputs[0];
  geConvDep->set_input_x(*geInputs[0]);
  return;
}
int NPUDepthwiseConv2D::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_ERROR;
}
OpBase *NPUDepthwiseConv2DCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                 const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto conv2Dparams = opDef.attr_as_DepthwiseConv2D();
  auto activationType = conv2Dparams->activationType();
  // unsupport activation type
  if (activationType != ActivationType_NO_ACTIVATION && ConverterToNpuActMode(activationType) == -1) {
    return nullptr;
  }

  std::unique_ptr<NPUDepthwiseConv2D> op(new NPUDepthwiseConv2D(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    return nullptr;
  }

  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore depthwise conv's filter from int8 to float failed!");
      return nullptr;
    }
  }

  if (opDef.quantType() == QuantType_AwareTraining) {
    auto ret = InverseQuantization(inputs[1]);
    if (ret != RET_OK) {
      MS_LOGE("restore depthwise conv's filter from int8 to float failed!");
      return nullptr;
    }

    HWCK2CkHW<float>(inputs[1]);
    if (inputs.size() > 2) {
      auto ret = InverseQuantization(inputs[2]);
      if (ret != RET_OK) {
        MS_LOGE("restore depthwise conv's bias from int8 to float failed!");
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

REG_OP(kNPU, OpT_DepthwiseConv2D, NPUDepthwiseConv2DCreate)
}  // namespace predict_c
}  // namespace mindspore
