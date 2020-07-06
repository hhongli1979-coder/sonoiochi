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

#include "scatter_nd.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpScatterND::OpScatterND(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpScatterND");
  auto scatterNDParam = opDef.attr_as_Scatter();
  MS_ASSERT(scatterNDParam != nullptr);
}

template <typename T>
int OpScatterND::CalOutputShape(const Tensor *shapeTensor) {
  MS_ASSERT(shapeTensor->GetDims().size() == 1);

  auto shapeSize = shapeTensor->GetElementSize();
  auto data = reinterpret_cast<T*>(shapeTensor->GetData());
  for (size_t i = 0; i < shapeSize; i++) {
    shape.push_back(data[i]);
  }
  return RET_OK;
}

int OpScatterND::CheckShape(const Tensor *indicesTensor, const Tensor *inTensor) {
  auto indicesDims = indicesTensor->GetDims();
  MS_ASSERT(indicesDims.size() == 2);

  if (indicesDims[indicesDims.size() - 1] > shape.size()) {
    MS_LOGE("The last dimension of indices can be at most the rank of shape.");
    return RET_ERROR;
  }

  Vector<int64_t> expectedDims;
  for (size_t i = 0; i < indicesDims.size() - 1; i++) {
    expectedDims.push_back(indicesDims[i]);
  }
  for (size_t i = indicesDims[indicesDims.size() - 1]; i < shape.size(); i++) {
    expectedDims.push_back(shape[i]);
  }

  if (expectedDims != inTensor->GetDims()) {
    MS_LOGE("The shape of updates tensor is not expected.");
    return RET_ERROR;
  }

  return RET_OK;
}

int OpScatterND::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kScatterNDInputNum) {
    MS_LOGE("OpScatterND should has %d inputs, actual : %zu", kScatterNDInputNum, inputs.size());
    return RET_ERROR;
  }

  auto shapeTensor = inputs.at(kShapeIndex);
  MS_ASSERT(shapeTensor != nullptr);
  MS_ASSERT(shapeTensor->GetDims().size() == 1);
  auto indicesTensor = inputs.at(kIndicesIndex);
  MS_ASSERT(indicesTensor != nullptr);
  auto inTensor = inputs.at(kUpdatesIndex);
  MS_ASSERT(inTensor != nullptr);
  auto outTensor = outputs.at(0);
  MS_ASSERT(outTensor != nullptr);

  switch (shapeTensor->GetDataType()) {
    case DataType_DT_INT8: {
      CalOutputShape<int8_t>(shapeTensor);
    } break;
    case DataType_DT_INT32: {
      CalOutputShape<int32_t>(shapeTensor);
    } break;
    case DataType_DT_FLOAT: {
      CalOutputShape<float>(shapeTensor);
    } break;
    case DataType_DT_UINT32: {
      CalOutputShape<uint32_t>(shapeTensor);
    } break;
    default: {
      MS_LOGE("ScatterND shape tensor has unsupported dataType: %d", shapeTensor->GetDataType());
      return RET_ERROR;
    }
  }

  auto ret = CheckShape(indicesTensor, inTensor);
  if (ret != RET_OK) {
    MS_LOGE("OpScatterND check shape failed.");
  }

  outputs.front()->SetFormat(inTensor->GetFormat());
  outputs.front()->SetDims(shape);
  outputs.front()->SetDataType(inTensor->GetDataType());

  return RET_OK;
}

int OpScatterND::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inTensor = inputs.at(kUpdatesIndex);
  MS_ASSERT(inTensor != nullptr);
  auto outTensor = outputs.at(0);
  MS_ASSERT(outTensor != nullptr);

  inputStride = 1;
  for (size_t i = 1; i < inTensor->GetDims().size(); i++) {
    inputStride *= inTensor->GetDims()[i];
  }

  for (size_t i = 0; i < outTensor->GetDims().size(); i++) {
    outputStride.push_back(outTensor->Stride(i));
  }
  return RET_OK;
}

template <typename T>
int OpScatterND::ScatterNDRun(const Vector<mindspore::predict_c::Tensor *> &inputs,
                              const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto indices = inputs[kIndicesIndex];
  auto input = inputs[kUpdatesIndex];
  auto output = outputs[0];
  MS_ASSERT(indices != nullptr);
  MS_ASSERT(input != nullptr);
  MS_ASSERT(output != nullptr);

  auto srcData = static_cast<T *>(input->GetData());
  auto dstData = static_cast<T *>(output->GetData());
  (void)memset(dstData, 0, output->GetElementSize() * sizeof(T));

  auto indicesDims = indices->GetDims();
  auto indicesData = indices->GetData();

  for (size_t outer = 0; outer < indicesDims[0]; outer++) {
    int outputOffset = 0;
    for (size_t inner = 0; inner < indicesDims[1]; inner++) {
      int indicesOffest = outer * indicesDims[1] + inner;
      outputOffset += outputStride[inner] * (*((int32_t *)indicesData + indicesOffest));
    }
    (void)memcpy(dstData + outputOffset, srcData + outer * inputStride, inputStride * sizeof(T));
  }

  return RET_OK;
}

int OpScatterND::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto curFormat = inputs[kUpdatesIndex]->GetFormat();
  // Only support Nhwc format for tensorflow
  auto ret = PreExecute(inputs, outputs, Format_NHWC);
  if (ret != RET_OK) {
    MS_LOGE("OpScatterND PreExecute failed.");
  }

  switch (inputs[kUpdatesIndex]->GetDataType()) {
    case DataType_DT_UINT8: {
      ScatterNDRun<uint8_t>(inputs, outputs);
    } break;
    case DataType_DT_INT32: {
      ScatterNDRun<int32_t>(inputs, outputs);
    } break;
    case DataType_DT_FLOAT: {
      ScatterNDRun<float>(inputs, outputs);
    } break;
    case DataType_DT_INT8: {
      ScatterNDRun<int8_t>(inputs, outputs);
    } break;
    case DataType_DT_UINT32: {
      ScatterNDRun<uint32_t>(inputs, outputs);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", inputs[kUpdatesIndex]->GetDataType());
      return RET_ERROR;
    }
  }

  ret = PostExecute(inputs, outputs, curFormat);
  if (ret != RET_OK) {
    MS_LOGE("OpScatterND PostExecute failed.");
  }
  return RET_OK;
}

OpBase *ScatterNDCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpScatterND> op(new (std::nothrow) OpScatterND(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new OpScatterND return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpScatterND InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpScatterND Init Failed");
    return nullptr;
  }
  return op.release();
}

REG_OP(kCPU, OpT_Scatter, ScatterNDCreate)
}  // namespace predict_c
}  // namespace mindspore
