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

#include "operator/npu/npu_pooling.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
NPUOpPooling::NPUOpPooling(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpPooling(inputs, outputs, opDef, ctx, desc) {
  name = String(opDef.name()->c_str());
}

NPUOpPooling::~NPUOpPooling() {}

int NPUOpPooling::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = OpPooling::Init(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  gePooling->set_attr_pad(ge::AttrValue::LIST_INT({padUp, padDown, padLeft, padRight}));
  return RET_OK;
}

int NPUOpPooling::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto format = inputs.front()->GetFormat();
  auto ret = OpPooling::InferShape(inputs, outputs);
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int NPUOpPooling::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_OK;
}

int NPUOpPooling::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  geInputs_.resize(inputs.size());
  gePooling = std::make_shared<ge::op::Pooling>(name);

  if (poolingMode == PoolMode_MAX_POOLING) {
    gePooling->set_attr_mode(0);
  } else if (poolingMode == PoolMode_MEAN_POOLING) {
    gePooling->set_attr_mode(1);
  } else {
    gePooling->set_attr_mode(2);
  }

  gePooling->set_attr_global_pooling(global);
  gePooling->set_attr_window(ge::AttrValue::LIST_INT({windowH, windowW}));

  gePooling->set_attr_stride(ge::AttrValue::LIST_INT({strideH, strideW}));
  gePooling->set_attr_pad(ge::AttrValue::LIST_INT({padUp, padDown, padLeft, padRight}));

  if (padMode == PadMode_VALID) {
    gePooling->set_attr_pad_mode(5);
  } else if (padMode == PadMode_SAME) {
    gePooling->set_attr_pad_mode(6);
  } else {
    gePooling->set_attr_pad_mode(0);
  }

  if (padMode == PadMode_CAFFE) {
    if (roundMode == RoundMode_FLOOR) {
      gePooling->set_attr_ceil_mode(1);  // DOMI_POOLING_FLOOR
    } else {
      gePooling->set_attr_ceil_mode(0);  // DOMI_POOLING_CEIL
    }
    gePooling->set_attr_data_mode(0);  // DOMI_CAFFE_DATA_MODE
  } else {
    gePooling->set_attr_data_mode(1);  // TENSORFLOW_DATA_MODE
  }

  return 0;
}

Unique_ptr<ge::Operator> NPUOpPooling::GetNpuOp() { return gePooling; }

void NPUOpPooling::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                              const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  geInputs_[0] = geInputs[0];
  gePooling->set_input_x(*geInputs[0]);
  return;
}

int NPUOpPooling::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  return RET_ERROR;
}

OpBase *NPUPoolingCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  std::unique_ptr<NPUOpPooling> op(new NPUOpPooling(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    return nullptr;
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

REG_OP(kNPU, OpT_Pooling, NPUPoolingCreate)
}  // namespace predict_c
}  // namespace mindspore
