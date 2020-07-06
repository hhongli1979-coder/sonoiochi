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

#include "shape.h"

namespace mindspore {
namespace predict_c {
OpShape::OpShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpShapeFloat32");
  name = opDef.name()->data();
  fmk = opDef.fmkType();
}

int OpShape::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                  const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpShape::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                     const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kShapeInputNum);
  MS_ASSERT(outputs.size() == kShapeOutputNum);

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  MS_ASSERT(outTensor->GetData() != nullptr);
  const auto &inShape = inTensor->GetDims();
  auto outData = static_cast<int32_t *>(outTensor->GetData());
  for (size_t i = 0; i < inShape.size(); i++) {
    outData[i] = int32_t(inShape.at(i));
  }

  return RET_OK;
}

int OpShape::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  if (inputs.size() != kShapeInputNum) {
    MS_LOGE("The number of input for shape must be %u, nodeName: %s", kShapeInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kShapeOutputNum) {
    MS_LOGE("The number of output for shape must be %u, nodeName: %s", kShapeOutputNum, name.c_str());
    return RET_ERROR;
  }

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);

  int64_t vec[] = {int64_t(inputs.front()->GetDims().size())};

  outputs.front()->SetDims(Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])));
  outputs.front()->SetDataType(DataType_DT_INT32);
  outputs.front()->SetFormat(fmk == FmkType_TF ? Format_NHWC : Format_NCHW);
  // todo(00500767) do Special for openclose
  auto status = outputs.front()->MallocData();
  if (status != RET_OK) {
    MS_LOGE("OutTensor MallocData error: %d, nodeName: %s", status, this->name.c_str());
    return RET_ERROR;
  }
  status = this->Execute(inputs, outputs);
  if (status != RET_OK) {
    MS_LOGE("OpShape Execute failed: %d", status);
    return status;
  }
  MS_ASSERT(outTensor->GetData() != nullptr);
  return RET_OK;
}

OpBase *ShapeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpShape(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpShape return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpShape InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpShape Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPUInferShape, OpT_Shape, ShapeCreate)

}  // namespace predict_c
}  // namespace mindspore
