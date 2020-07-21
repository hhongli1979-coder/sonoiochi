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

#include "local_response_norm.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpLocalResponseNorm::OpLocalResponseNorm(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                         const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpLocalResponseNorm");
  auto lrnParam = opDef.attr_as_LocalResponseNormalization();
  depth_radius = lrnParam->depth_radius();
  bias = lrnParam->bias();
  alpha = lrnParam->alpha();
  beta = lrnParam->beta();
}

int OpLocalResponseNorm::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                                 const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // only support NHWC format
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);

  auto inTensor = inputs.front();
  MS_ASSERT(inTensor->GetFormat() == Format_NHWC);
  auto outTensor = outputs.front();

  auto inPtr = static_cast<float *>(inTensor->GetData());
  auto ouPtr = static_cast<float *>(outTensor->GetData());

  int N = inTensor->Batch();
  int H = inTensor->Height();
  int W = inTensor->Width();
  int C = inTensor->Channel();

  int outSize = N * H * W;
  for (int i = 0; i < outSize; i++) {
    auto inData = inPtr + i * C;
    auto outData = ouPtr + i * C;
    for (int j = 0; j < C; j++) {
      int left, right;
      left = std::max(0, j - depth_radius);
      right = std::min(C -1, j + depth_radius);

      float sum = 0.0;
      for (int k = left; k <= right; k++) {
        sum += pow((inData + k)[0], 2);
      }
      (outData + j)[0] = (inData + j)[0] / float(pow((double)(sum * alpha + bias), beta));
    }
  }

  return RET_OK;
}

OpBase *LocalResponseNormCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpLocalResponseNorm(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpLocalResponseNorm return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLocalResponseNorm InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLocalResponseNorm Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_LocalResponseNormalization, LocalResponseNormCreate)
}  // namespace predict_c
}  // namespace mindspore