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
#if USE_HIAI_DDK
#include "operator/npu/npu_mean.h"
#include "operator/npu/npu_op_common.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "common_c/utils.h"


namespace mindspore {
namespace predict_c {
NPUOpMean::NPUOpMean(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpMean(inputs, outputs, opDef, ctx, desc) {
  name = String(opDef.name()->c_str());
}

int NPUOpMean::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int NPUOpMean::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return OpMean::InferShape(inputs, outputs);
}

int NPUOpMean::InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  auto inTensor = inputs.front();
  auto inShape = inTensor->GetDims();
  auto inNDim = inShape.size();
  npuInputs.resize(inputs.size() + 2);

  // Using ReduceSum + Scale to implement ReduceMean
  // ReduceSum node
  npuOpReduce = std::make_shared<ge::op::ReduceSum>(name + "_reducesum");
  auto weightConst = std::make_shared<ge::op::Const>(name + "_reducesum_w");
  ge::TensorPtr weightTensor = std::make_shared<ge::Tensor>();
  Vector<int32_t> axis;
  for (auto x : axises) {
    if (x < 0) {
      axis.push_back(inNDim + x);
    } else {
      axis.push_back(x);
    }
  }
  std::sort(axis.begin(), axis.end());
  Vector<int64_t> weightShape;
  weightShape.emplace_back(axis.size());
  ge::TensorDesc tensorDesc(ge::Shape(weightShape), ge::FORMAT_NCHW, ge::DT_INT32);
  weightTensor->SetTensorDesc(tensorDesc);
  weightTensor->SetData(reinterpret_cast<uint8_t *>(axis.data()), axis.size() * sizeof(int32_t));
  weightConst->set_attr_value(weightTensor);
  npuInputs[1] = weightConst;
  npuOpReduce->set_input_w(*weightConst);
  npuOpReduce->set_attr_keep_dims(keepDims);
  // Scale node
  npuOpScale = std::make_shared<ge::op::Scale>(name + "_Scale");
  npuOpScale->set_input_x(*npuOpReduce);
  npuOpScale->set_attr_axis(0);
  // Add filter node(fill with scale)
  float scale = 1;
  for (size_t i = 0; i < axis.size(); i++) {
    scale /= inShape[axis[i]];
  }
  Vector<int64_t> scale_shape = inShape;
  if (keepDims) {
    for (size_t i = 0; i < axis.size(); i++) {
      scale_shape[axis[i]] = 1;
    }
  } else {
    const int64_t kDelFlag = -2;
    for (size_t i = 0; i < axis.size(); ++i) {
      scale_shape[axis[i]] = kDelFlag;
    }
    scale_shape.erase(remove(scale_shape.begin(), scale_shape.end(), kDelFlag), scale_shape.end());
  }
  int size = 1;
  for (auto i : scale_shape) {
    size *= i;
  }
  Vector<float> data(size, scale);
  auto weightConst2 = std::make_shared<ge::op::Const>(name + "_scale_w");
  ge::TensorPtr weightTensor2 = std::make_shared<ge::Tensor>();
  ge::TensorDesc tensorDesc2(ge::Shape(scale_shape), ge::FORMAT_NCHW, ge::DT_FLOAT);
  weightTensor2->SetTensorDesc(tensorDesc2);
  weightTensor2->SetData((uint8_t *)data.data(), data.size() * sizeof(float));
  weightConst2->set_attr_value(weightTensor2);
  npuInputs[2] = weightConst2;
  npuOpScale->set_input_filter(*weightConst2);
  return RET_OK;
}

Unique_ptr<ge::Operator> NPUOpMean::GetNpuOp() { return npuOpScale; }

void NPUOpMean::SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const Vector<Unique_ptr<ge::Operator>> &geInputs) {
  if (geInputs.size() == 0) {
    MS_LOGE("param invalid");
    return;
  }
  auto ret = InitNpuOp(inputs, outputs);
  MS_ASSERT(ret == RET_OK);
  npuInputs[0] = geInputs[0];
  npuOpReduce->set_input_x(*geInputs[0]);
}
OpBase *NPUOpMeanCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (ctx->deviceCtx.type != DT_NPU) {
    return nullptr;
  }

  auto *op = new (std::nothrow) NPUOpMean(inputs, outputs, opDef, ctx, desc);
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

REG_OP(kNPU, OpT_Mean, NPUOpMeanCreate)
}  // namespace predict_c
}  // namespace mindspore
#endif