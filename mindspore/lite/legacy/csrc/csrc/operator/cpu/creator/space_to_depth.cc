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

#include <src/operator/cpu/fp32/space_to_depth_fp32.h>
#include "space_to_depth.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpSpaceToDepth::OpSpaceToDepth(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpSpaceToDepth");
  auto param = opDef.attr_as_SpaceToDepth();
  MS_ASSERT(param != nullptr);
  blockSize = param->blockSize();
  MS_ASSERT(blockSize > 0);
  format = param->format();
}

int OpSpaceToDepth::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();
  MS_ASSERT(xShape.size() == 4);
  Vector<int64_t> outputShape(4);
  if (format == Format_NCHW) {
    MS_ASSERT(xShape[2] >= blockSize && xShape[2] % blockSize == 0);
    MS_ASSERT(xShape[3] >= blockSize && xShape[3] % blockSize == 0);
    outputShape = {xShape[0], xShape[1] * blockSize * blockSize, xShape[2] / blockSize, xShape[3] / blockSize};
  } else if (format == Format_NHWC) {
    MS_ASSERT(xShape[1] >= blockSize && xShape[1] % blockSize == 0);
    MS_ASSERT(xShape[2] >= blockSize && xShape[2] % blockSize == 0);
    outputShape = {xShape[0], xShape[1] / blockSize, xShape[2] / blockSize, xShape[3] * blockSize * blockSize};
  } else {
    MS_LOGE("Format %s is not supported by op spaceToDepth", EnumNameFormat(format));
    return RET_ERROR;
  }
  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  return RET_OK;
}

OpBase *SpaceToDepthCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) SpaceToDepthFp32(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpSpaceToDepth return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSpaceToDepth InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSpaceToDepth Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_SpaceToDepth, SpaceToDepthCreate)
}  // namespace predict_c
}  // namespace mindspore