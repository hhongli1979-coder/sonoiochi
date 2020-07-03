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
#if USE_HIAI_DDK
#include "operator/npu/npu_deconvolution.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
NPUOpDeconv::NPUOpDeconv(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {
  auto deConv2Dparams = opDef.attr_as_DeConv2D();
  hasBias = deConv2Dparams->hasBias();
}

NPUOpDeconv::~NPUOpDeconv() {}

int NPUOpDeconv::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ConvBase::Init in Resize failed: %d", ret);
    return ret;
  }
  geDeconv->set_attr_pad(ge::AttrValue::LIST_INT({orgpadH, orgpadH, orgpadW, orgpadW}));
  return RET_OK;
}

int NPUOpDeconv::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ConvBase::InferShape failed: %d", ret);
    return ret;
  }

  return RET_OK;
}

int NPUOpDeconv::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ConvBase::Init failed: %d", ret);
    return ret;
  }
  return RET_OK;
}

int NPUOpDeconv::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (hasBias) {
    MS_ASSERT(inputs.size() == 3);
  } else {
    MS_ASSERT(inputs.size() == 2);
  }
  MS_ASSERT(outputs.size() == 1);
  geInputs_.resize(inputs.size() + 2);
  geDeconv = std::make_shared<ge::op::Deconvolution>(name);
  auto weightConst = std::make_shared<ge::op::Const>(name + "_w");
  auto weightTensor = ConverterToNpuTensor(*inputs[1]);
#if USE_HIAI_DDK
  weightConst->set_attr_value(weightTensor);
#else
  weightConst->set_attr_value(*weightTensor.get());
#endif
  geInputs_[1] = weightConst;
  geDeconv->set_input_filter(*weightConst);
  MS_ASSERT(inputs[0]->GetNDim() == 4);
  MS_ASSERT(inputs[1]->GetNDim() == 4);
  Vector<int32_t> inputdims;
  for (auto dim : inputs[0]->GetDims()) {
    inputdims.push_back((int32_t)dim);
  }
  Vector<int32_t> filterdims;
  for (auto dim : inputs[1]->GetDims()) {
    filterdims.push_back((int32_t)dim);
  }
  Vector<int32_t> outputdims;
  outputdims.push_back(inputdims.at(0));
  outputdims.push_back(filterdims.at(1) * 1);
  int kernel_ext_h = dilateH * (filterdims[2] - 1) + 1;
  int kernel_ext_w = dilateW * (filterdims[3] - 1) + 1;
  int output_h = (inputdims[2] - 1) * strideH + kernel_ext_h - padH - padH;
  int output_w = (inputdims[3] - 1) * strideW + kernel_ext_w - padW - padW;
  outputdims.push_back(output_h);
  outputdims.push_back(output_w);
  geInputs_[2] =
    ConverterToVectorConst(outputdims, {(int64_t)outputdims.size()}, DataType_DT_INT32, name + "_outputsize");
  geDeconv->set_input_input_sizes(*geInputs_[2]);
  // <Attr>
  geDeconv->set_attr_format(0);  // nchw
  geDeconv->set_attr_kernel(ge::AttrValue::LIST_INT({kernelH, kernelW}));
  geDeconv->set_attr_stride(ge::AttrValue::LIST_INT({strideH, strideW}));
  geDeconv->set_attr_dilation(ge::AttrValue::LIST_INT({dilateH, dilateW}));
  geDeconv->set_attr_group(1);
  geDeconv->set_attr_pad(ge::AttrValue::LIST_INT({orgpadH, orgpadH, orgpadW, orgpadW}));
  if (padMode == PadMode_VALID) {
    geDeconv->set_attr_pad_mode(5);
  } else if (padMode == PadMode_SAME) {
    geDeconv->set_attr_pad_mode(6);
  } else {
    geDeconv->set_attr_pad_mode(0);
  }

  if (hasBias) {
    MS_LOGI("==============> add biasAdd");
    geBiasAdd = std::make_shared<ge::op::BiasAdd>(name + "_bias");
    // <Input> x
    geBiasAdd->set_input_x(*geDeconv);
    // <Input> bias
    auto biasConst = std::make_shared<ge::op::Const>(name + "_b");
    auto biasTensor = ConverterToNpuTensor(*inputs[2]);
    auto biasDesc = biasTensor->GetTensorDesc();
    MS_LOGI("================> set bias shape 1 %ld 1 1", outputChannel);
    biasDesc.SetShape(ge::Shape({1, outputChannel, 1, 1}));
    biasTensor->SetTensorDesc(biasDesc);
#if USE_HIAI_DDK
    biasConst->set_attr_value(biasTensor);
#else
    biasConst->set_attr_value(*biasTensor.get());
#endif
    geInputs_[3] = biasConst;
    geBiasAdd->set_input_bias(*biasConst);
  }
  inputs[1]->ResetData();
  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpDeconv::GetNpuOp() {
  if (hasBias) {
    MS_ASSERT(geBiasAdd != nullptr);
    return geBiasAdd;
  } else {
    MS_ASSERT(geDeconv != nullptr);
    return geDeconv;
  }
}

void NPUOpDeconv::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  MS_ASSERT(geInputs.size() >= 1);
  MS_ASSERT(geInputs[0] != nullptr);
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  geInputs_[0] = geInputs[0];
  geDeconv->set_input_x(*geInputs[0]);
  return;
}
int NPUOpDeconv::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_ERROR;
}
OpBase *NPUDeConv2DCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    MS_LOGE("return nullptr because type != DT_NPU");
    return nullptr;
  }

  auto deConv2Dparams = opDef.attr_as_DeConv2D();
  auto activationType = deConv2Dparams->activationType();
  // unsupport activation type
  if (activationType != ActivationType_NO_ACTIVATION && ConverterToNpuActMode(activationType) == -1) {
    MS_LOGE("return nullptr because unsupport activation type: %d", activationType);
    return nullptr;
  }

  std::unique_ptr<NPUOpDeconv> op(new NPUOpDeconv(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("return nullptr because new failed");
    return nullptr;
  }

  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore conv's filter from int8 to float failed!");
      return nullptr;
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

REG_OP(kNPU, OpT_DeConv2D, NPUDeConv2DCreate)
}  // namespace predict_c
}  // namespace mindspore
#endif