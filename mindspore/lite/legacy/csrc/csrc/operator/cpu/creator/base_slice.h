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

#ifndef MINDSPORE_PREDICT_BASE_SLICE_H
#define MINDSPORE_PREDICT_BASE_SLICE_H

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
#define kSliceMinDim1 1
#define kSliceMinDim5 5
#define kSliceMaxDim4 4
#define kSliceMaxDim8 8

class OpBaseSlice : public OpBase {
 public:
  OpBaseSlice(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
              const InnerContext *ctx, const OpDesc &desc)
      : OpBase(inputs, outputs, &opDef, ctx) {}

  ~OpBaseSlice() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override = 0;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override = 0;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override = 0;

 protected:
  Vector<int64_t> begins;
  Vector<int64_t> ends;
  Vector<int64_t> strides;

  // output: [begin, end) & stride
  template <typename T>
  STATUS DoSlice(void *inData, Vector<int64_t> inShape, Tensor *outTensor) {
    size_t dimNumber = inShape.size();
    if (dimNumber <= kSliceMaxDim4 && dimNumber >= kSliceMinDim1) {
      return DoSlice4D<T>(inData, inShape, outTensor);
    } else if (dimNumber <= kSliceMaxDim8 && dimNumber >= kSliceMinDim5) {
      return DoSlice8D<T>(inData, inShape, outTensor);
    } else {
      MS_LOGE("Slice Op only support %d-%dD, node : %s", kSliceMinDim1, kSliceMaxDim8, name.c_str());
      return RET_ERROR;
    }
  }

  template <typename T>
  STATUS DoSlice4D(void *inData, Vector<int64_t> inShape, Tensor *outTensor) {
    MS_ASSERT(outTensor != nullptr);
    size_t dimNumber = inShape.size();
    if (dimNumber > kSliceMaxDim4 || dimNumber < kSliceMinDim1) {
      MS_LOGE("Slice Op only support %d-%dD, node : %s", kSliceMinDim1, kSliceMaxDim4, name.c_str());
      return RET_ERROR;
    }
    auto oldBegins = begins;
    auto oldEnds = ends;
    auto oldStrides = strides;
    size_t fillDimNumer = kSliceMaxDim4 - dimNumber;
    inShape.insert(inShape.begin(), fillDimNumer, 1);
    begins.insert(begins.begin(), fillDimNumer, 0);
    strides.insert(strides.begin(), fillDimNumer, 1);
    strides = Vector<int64_t>(kSliceMaxDim4, 1);
    for (size_t i = 0; i < fillDimNumer; i++) {
      ends.insert(ends.begin(), 1, inShape.at(i));
    }

    for (size_t i = 0; i < ends.size(); i++) {
      MS_ASSERT(begins.at(i) >= 0);
      MS_ASSERT(ends.at(i) <= inShape.at(i));
    }
    Vector<int32_t> chunkSize(4, 1);
    chunkSize.at(3) = 1;
    chunkSize.at(2) = chunkSize.at(3) * inShape.at(3);
    chunkSize.at(1) = chunkSize.at(2) * inShape.at(2);
    chunkSize.at(0) = chunkSize.at(1) * inShape.at(1);

    T *casedInData = static_cast<T *>(inData);
    T *casedOutData = static_cast<T *>(outTensor->GetData());
    MS_ASSERT(casedInData != nullptr);
    MS_ASSERT(casedOutData != nullptr);

    size_t dstIdx = 0;
    for (size_t d0 = begins.at(0); d0 < ends.at(0); d0 += strides.at(0)) {
      for (size_t d1 = begins.at(1); d1 < ends.at(1); d1 += strides.at(1)) {
        for (size_t d2 = begins.at(2); d2 < ends.at(2); d2 += strides.at(2)) {
          for (size_t d3 = begins.at(3); d3 < ends.at(3); d3 += strides.at(3)) {
            casedOutData[dstIdx++] =
              casedInData[d0 * chunkSize.at(0) + d1 * chunkSize.at(1) + d2 * chunkSize.at(2) + d3 * chunkSize.at(3)];
          }
        }
      }
    }
    begins = oldBegins;
    ends = oldEnds;
    strides = oldStrides;
    return RET_OK;
  }

  template <typename T>
  STATUS DoSlice8D(void *inData, Vector<int64_t> inShape, Tensor *outTensor) {
    MS_ASSERT(outTensor != nullptr);
    size_t dimNumber = inShape.size();
    if (dimNumber > kSliceMaxDim8 || dimNumber < kSliceMinDim5) {
      MS_LOGE("Slice Op only support %d-%dD, node : %s", kSliceMinDim5, kSliceMaxDim8, name.c_str());
      return RET_ERROR;
    }
    auto oldBegins = begins;
    auto oldEnds = ends;
    auto oldStrides = strides;
    size_t fillDimNumer = kSliceMaxDim8 - dimNumber;
    inShape.insert(inShape.begin(), fillDimNumer, 1);
    begins.insert(begins.begin(), fillDimNumer, 0);
    strides.insert(strides.begin(), fillDimNumer, 1);
    strides = Vector<int64_t>(kSliceMaxDim8, 1);
    for (size_t i = 0; i < fillDimNumer; i++) {
      ends.insert(ends.begin(), 1, inShape.at(i));
    }

    for (size_t i = 0; i < ends.size(); i++) {
      MS_ASSERT(begins.at(i) >= 0);
      MS_ASSERT(ends.at(i) <= inShape.at(i));
    }
    Vector<int32_t> chunkSize(8, 1);
    chunkSize.at(7) = 1;
    chunkSize.at(6) = inShape.at(7);
    chunkSize.at(5) = chunkSize.at(6) * inShape.at(6);
    chunkSize.at(4) = chunkSize.at(5) * inShape.at(5);
    chunkSize.at(3) = chunkSize.at(4) * inShape.at(4);
    chunkSize.at(2) = chunkSize.at(3) * inShape.at(3);
    chunkSize.at(1) = chunkSize.at(2) * inShape.at(2);
    chunkSize.at(0) = chunkSize.at(1) * inShape.at(1);

    T *casedInData = static_cast<T *>(inData);
    T *casedOutData = static_cast<T *>(outTensor->GetData());
    MS_ASSERT(casedInData != nullptr);
    MS_ASSERT(casedOutData != nullptr);

    size_t dstIdx = 0;
    for (size_t d0 = begins.at(0); d0 < ends.at(0); d0 += strides.at(0)) {
      for (size_t d1 = begins.at(1); d1 < ends.at(1); d1 += strides.at(1)) {
        for (size_t d2 = begins.at(2); d2 < ends.at(2); d2 += strides.at(2)) {
          for (size_t d3 = begins.at(3); d3 < ends.at(3); d3 += strides.at(3)) {
            for (size_t d4 = begins.at(4); d4 < ends.at(4); d4 += strides.at(4)) {
              for (size_t d5 = begins.at(5); d5 < ends.at(5); d5 += strides.at(5)) {
                for (size_t d6 = begins.at(6); d6 < ends.at(6); d6 += strides.at(6)) {
                  for (size_t d7 = begins.at(7); d7 < ends.at(7); d7 += strides.at(7)) {
                    casedOutData[dstIdx++] =
                      casedInData[d0 * chunkSize.at(0) + d1 * chunkSize.at(1) + d2 * chunkSize.at(2) +
                                  d3 * chunkSize.at(3) + d4 * chunkSize.at(4) + d5 * chunkSize.at(5) +
                                  d6 * chunkSize.at(6) + d7 * chunkSize.at(7)];
                  }
                }
              }
            }
          }
        }
      }
    }
    begins = oldBegins;
    ends = oldEnds;
    strides = oldStrides;
    return RET_OK;
  }
};
};  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_BASE_SLICE_H
