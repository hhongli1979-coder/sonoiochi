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

#ifndef MINDSPORE_PREDICT_TILE_H
#define MINDSPORE_PREDICT_TILE_H


#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"

namespace mindspore {
namespace predict_c {
#define kTileInputNum 1
#define kTileOutputNum 1

class OpTile : public OpBase {
 public:
  OpTile(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
         const InnerContext *ctx, const OpDesc &desc);

  ~OpTile() override = default;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  template <typename T>
  STATUS TileOneDimension(T *inData, T *outData, size_t dim) {
    MS_ASSERT(inData != nullptr);
    MS_ASSERT(outData != nullptr);
    size_t srcDimSize = inShape.at(dim);
    if (dim == multiples.size() - 1) {
      DoCopy(inData, outData, srcDimSize, multiples.at(dim));
      return RET_OK;
    }
    for (size_t i = 0; i < srcDimSize; i++) {
      for (size_t j = 0; j < multiples.at(dim); j++) {
        TileOneDimension(inData + inStrides.at(dim) * i, outData + outStrides.at(dim) * (i + j * srcDimSize), dim + 1);
      }
    }
    return RET_OK;
  }

  template <typename T>
  STATUS DoCopy(T *inData, T *outData, size_t size, int32_t multiple) {
    MS_ASSERT(inData != nullptr);
    MS_ASSERT(outData != nullptr);
    for (size_t i = 0; i < multiple; i++) {
      (void)memcpy(outData, inData, size * sizeof(T));
      outData += size;
    }
    return RET_OK;
  }

 protected:
  Vector<int64_t> inShape;
  Vector<int32_t> multiples;
  Vector<size_t> inStrides;
  Vector<size_t> outStrides;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_TILE_H
