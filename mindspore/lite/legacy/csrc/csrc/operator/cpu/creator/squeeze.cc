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

#include "squeeze.h"

namespace mindspore {
namespace predict_c {
OpSqueeze::OpSqueeze(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpSqueezeFloat32");
  auto param = opDef.attr_as_Squeeze();
  MS_ASSERT(param != nullptr);
  auto axisV = param->axis();
  if (axisV != nullptr) {
    for (auto iter = axisV->begin(); iter != axisV->end(); iter++) {
      axisList.emplace_back(*iter);
    }
  }
}

int OpSqueeze::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                    const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpSqueeze::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto inputPtr = inputs[0]->GetData();
  auto outputPtr = outputs[0]->GetData();
  (void)memcpy(outputPtr, inputPtr, outputs[0]->GetDataSize());

  return RET_OK;
}

int OpSqueeze::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();
  Vector<int64_t> outputShape;
  if (axisList.size() == 0) {
    for (size_t i = 0; i < xShape.size(); i++) {
      int64_t dim = xShape[i];
      if (dim != 1) {
        outputShape.push_back(dim);
      }
    }
  } else {
    int axisItr = 0;
    for (int i = 0; i < xShape.size(); i++) {
      if (axisItr < axisList.size() && axisList[axisItr] == i) {
        axisItr++;
        continue;
      }
      outputShape.push_back(xShape[i]);
    }
  }
  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  return RET_OK;
}

OpBase *SqueezeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpSqueeze(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpSplit return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSqueeze InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSqueeze Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Squeeze, SqueezeCreate)
}  // namespace predict_c
}  // namespace mindspore
