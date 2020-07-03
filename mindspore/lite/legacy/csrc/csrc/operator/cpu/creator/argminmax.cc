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

#include "argminmax.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "csrc/operator/cpu/fp32/argminmax_fp32.h"

namespace mindspore {
namespace predict_c {
#define kArgMaxInputNum 1

OpArgMinMax::OpArgMinMax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  //axis_type_ 1: has axis ; 2:caffe default mod
  op_type_ = GetOpType(opDef);
  fmk_ = opDef.fmkType();
  MS_LOGD("buildin ops: %d", op_type_);
  if (op_type_ == OpT_ArgMax) {
    auto argMaxParam = opDef.attr_as_ArgMax();
    axis_ = argMaxParam->axis();
    axis_type_ = argMaxParam->axisType();
    top_k_ = argMaxParam->topK();
    out_max_value_ = argMaxParam->outMaxValue();
  } else {
    auto argMinParam = opDef.attr_as_ArgMin();
    axis_ = argMinParam->axis();
    axis_type_ = argMinParam->axisType();
    top_k_ = argMinParam->topK();
    out_max_value_ = argMinParam->outMaxValue();
  }
}

int OpArgMinMax::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kArgMaxInputNum) {
    MS_LOGE("argmax or argmin should has %d inputs, actual : %zu", kArgMaxInputNum, inputs.size());
    return RET_ERROR;
  }

  // argminmax common do not support top parameter
  if (fmk_ == FmkType_CAFFE && top_k_ != 1) {
    inputs[0]->SetFormat(Format_NC4HW4);
  }

  auto inputShape = inputs[0]->GetDims();
  Vector<int64_t> outputShape(inputShape.size(), 1);
  auto real_axis = (axis_ == -1) ? (inputShape.size() - 1) : axis_;

  if (fmk_ == FmkType_TF) {
    outputShape = inputShape;
    outputShape.remove(real_axis);
  } else if (fmk_ == FmkType_CAFFE) {
    if (axis_type_ == 1) {
      outputShape = inputShape;
      outputShape[real_axis] = top_k_;
    }
  } else {
    MS_LOGE("invalid fmk for argminmax : %d", fmk_);
  }

  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  return RET_OK;
}

OpBase *CreateFp32ArgMinMax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                            const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ArgMinMaxFp32> op(new ArgMinMaxFp32(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("ArgMaxFp32 InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("ArgMaxFp32 init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *ArgMinMaxCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32 argMax op.");
    auto op = CreateFp32ArgMinMax(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  return nullptr;
}

REG_OP(kCPU, OpT_ArgMax, ArgMinMaxCreate)
REG_OP(kCPU, OpT_ArgMin, ArgMinMaxCreate)
}  // namespace predict_c
}  // namespace mindspore
