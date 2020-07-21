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

#include "permute.h"


namespace mindspore {
namespace predict_c {
OpPermute::OpPermute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpPermuteFloat32");
  opType = GetOpType(opDef);
  switch (opType) {
    case OpT_Nchw2Nhwc:
      order = {0, 2, 3, 1};
      break;
    case OpT_Nhwc2Nchw:
      order = {0, 3, 1, 2};
      break;
    default:
      auto params = opDef.attr_as_Permute();
      MS_ASSERT(params != nullptr);
      for (auto d : *(params->order())) {
        order.push_back(d);
      }
      break;
  }

  fmkType = opDef.fmkType();
  name = String(opDef.name()->c_str());
}

int OpPermute::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                    const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpPermute::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpPermute::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();
  if (xShape.size() != order.size()) {
    MS_LOGE("input ndim %zu != order.size %zu", xShape.size(), order.size());
    return RET_ERROR;
  }
  Vector<int64_t> outputShape(xShape.size(), 0);

  for (int i = 0; i < order.size(); i++) {
    if (order[i] > xShape.size() - 1) {
      MS_LOGE("order[i] %d > shapesize %zu", order[i], xShape.size() - 1);
      return RET_ERROR;
    }
    outputShape[i] = xShape[order[i]];
  }

  outputs[0]->SetDims(outputShape);

  return RET_OK;
}

OpBase *PermuteCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpPermute(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpPermute return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpPermute InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpPermute Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPUInferShape, OpT_Permute, PermuteCreate)
}  // namespace predict_c
}  // namespace mindspore
