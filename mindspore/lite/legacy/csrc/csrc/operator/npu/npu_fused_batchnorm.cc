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
#include "operator/npu/npu_fused_batchnorm.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
NPUOpFusedBatchNorm::NPUOpFusedBatchNorm(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                         const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpFusedBatchNorm(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: NPUOpFusedBatchNorm");
  name = String(opDef.name()->c_str());
  auto param = opDef.attr_as_FusedBatchNorm();
  epsilon = param->epsilon();
  momentum = param->momentum();
  spatial = param->spatial();
}

int NPUOpFusedBatchNorm::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_OK;
}

//#define TF_BATCHNORM_SCALE_INDEX 0
//#define TF_BATCHNORM_BIAS_INDEX 1
//#define TF_BATCHNORM_MEAN_INDEX 2
//#define TF_BATCHNORM_VARIANCE_INDEX 3
int NPUOpFusedBatchNorm::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  Unique_ptr<ge::op::BatchNormExt2> op(new ge::op::BatchNormExt2(name));
  if (inputs.size() != 5) {
    return RET_ERROR;
  }
  geInputs_.resize(inputs.size());

  auto weightConst = std::make_shared<ge::op::Const>(name + "_s");
  auto weightTensor = ConverterToNpuTensor(*inputs[1]);
  weightConst->set_attr_value(weightTensor);
  geInputs_[1] = weightConst;
  op->set_input_scale(*weightConst);

  auto biasConst = std::make_shared<ge::op::Const>(name + "_b");
  auto biasTensor = ConverterToNpuTensor(*inputs[2]);
  biasConst->set_attr_value(biasTensor);
  geInputs_[2] = biasConst;
  op->set_input_offset(*biasConst);

  auto meanConst = std::make_shared<ge::op::Const>(name + "_m");
  auto meanTensor = ConverterToNpuTensor(*inputs[3]);
  meanConst->set_attr_value(meanTensor);
  geInputs_[3] = meanConst;
  op->set_input_mean(*meanConst);

  auto varConst = std::make_shared<ge::op::Const>(name + "_v");
  auto varTensor = ConverterToNpuTensor(*inputs[4]);
  varConst->set_attr_value(varTensor);
  geInputs_[4] = varConst;
  op->set_input_variance(*varConst);

  op->set_attr_epsilon(epsilon);
  op->set_attr_momentum(momentum);
  // op->set_attr_

  geOp = op;

  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpFusedBatchNorm::GetNpuOp() { return geOp; }

void NPUOpFusedBatchNorm::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                     const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  geInputs_[0] = geInputs[0];
  geOp->set_input_x(*geInputs[0]);

  return;
}

OpBase *NPUOpFusedBatchNormCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                  const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto *op = new (std::nothrow) NPUOpFusedBatchNorm(inputs, outputs, opDef, ctx, desc);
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

REG_OP(kNPU, OpT_FusedBatchNorm, NPUOpFusedBatchNormCreate)
}  // namespace predict_c
}  // namespace mindspore
#endif