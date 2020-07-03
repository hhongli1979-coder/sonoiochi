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

#include "tile.h"
#include "csrc/op_common.h"

namespace mindspore {
namespace predict_c {
OpTile::OpTile(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpTileFloat32");
  auto params = opDef.attr_as_Tile();
  MS_ASSERT(params != nullptr);
  auto multiplesV = params->multiples();
  for (auto iter = multiplesV->begin(); iter != multiplesV->end(); iter++) {
    multiples.emplace_back(*iter);
  }
  name = opDef.name()->data();
}

int OpTile::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                 const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpTile::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                    const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kTileInputNum);
  MS_ASSERT(outputs.size() == kTileOutputNum);
  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  this->inStrides = ComputeStrides(inTensor->GetDims());
  this->outStrides = ComputeStrides(outTensor->GetDims());
  MS_ASSERT(inShape.size() == multiples.size());
  MS_ASSERT(outTensor->GetDims().size() == multiples.size());
  MS_ASSERT(this->inStrides.size() == multiples.size());
  MS_ASSERT(this->inStrides.size() == multiples.size());
  switch (outTensor->GetDataType()) {
    case DataType_DT_UINT8: {
      auto inData = static_cast<uint8_t *>(inTensor->GetData());
      auto outData = static_cast<uint8_t *>(outTensor->GetData());
      MS_ASSERT(inData != nullptr);
      MS_ASSERT(outData != nullptr);
      return TileOneDimension<uint8_t>(inData, outData, 0);
    };
    case DataType_DT_INT32: {
      auto inData = static_cast<int32_t *>(inTensor->GetData());
      auto outData = static_cast<int32_t *>(outTensor->GetData());
      MS_ASSERT(inData != nullptr);
      MS_ASSERT(outData != nullptr);
      return TileOneDimension<int32_t>(inData, outData, 0);
    };
    case DataType_DT_FLOAT: {
      auto inData = static_cast<float *>(inTensor->GetData());
      auto outData = static_cast<float *>(outTensor->GetData());
      MS_ASSERT(inData != nullptr);
      MS_ASSERT(outData != nullptr);
      return TileOneDimension<float>(inData, outData, 0);
    };
    case DataType_DT_INT8: {
      auto inData = static_cast<int8_t *>(inTensor->GetData());
      auto outData = static_cast<int8_t *>(outTensor->GetData());
      MS_ASSERT(inData != nullptr);
      MS_ASSERT(outData != nullptr);
      return TileOneDimension<int8_t>(inData, outData, 0);
    };
    case DataType_DT_UINT32: {
      auto inData = static_cast<uint32_t *>(inTensor->GetData());
      auto outData = static_cast<uint32_t *>(outTensor->GetData());
      MS_ASSERT(inData != nullptr);
      MS_ASSERT(outData != nullptr);
      return TileOneDimension<uint32_t>(inData, outData, 0);
    };
    default: {
      MS_LOGE("Unsupported dataType: %d", outTensor->GetDataType());
      return RET_ERROR;
    }
  }
}

int OpTile::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  if (inputs.size() != kTileInputNum) {
    MS_LOGE("The number of input for tile must be %u, nodeName: %s", kTileInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kTileOutputNum) {
    MS_LOGE("The number of output for tile must be %u, nodeName: %s", kTileOutputNum, GetOpName().c_str());
    return RET_ERROR;
  }
  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  inShape = inTensor->GetDims();
  Vector<int64_t> outShape;
  for (size_t i = 0; i < inShape.size(); i++) {
    outShape.push_back(inShape.at(i) * multiples.at(i));
  }
  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDims(outShape);
  return RET_OK;
}

OpBase *TileCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpTile(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpTile return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTile InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTile Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Tile, TileCreate)
}  // namespace predict_c
}  // namespace mindspore