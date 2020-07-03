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

#ifndef PREDICT_SRC_OPERATOR_CPU_X86_ARITHMETIC_OP_H_
#define PREDICT_SRC_OPERATOR_CPU_X86_ARITHMETIC_OP_H_

#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/op_common.h"
#include "op.h"

namespace mindspore {
namespace predict_c {
#define kArithOpInputNum 2
#define kArithOpOutputNum 1
#define kArithOpInputTensorIndex0 0
#define kArithOpInputTensorIndex1 1

template <typename T>
class OpArithmetic : public OpBase {
 public:
  OpArithmetic(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc)
      : OpBase(inputs, outputs, &opDef, ctx) {
    broadcasting = false;
    this->name = opDef.name()->data();
  };

  ~OpArithmetic() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    if (inputs.size() != kArithOpInputNum) {
      MS_LOGE("The number of input must be %u, nodeName: %s", kArithOpInputNum, name.c_str());
      return RET_ERROR;
    }
    if (outputs.size() != kArithOpOutputNum) {
      MS_LOGE("The number of output must be %u, nodeName: %s", kArithOpOutputNum, name.c_str());
      return RET_ERROR;
    }
    auto tensor0 = inputs.at(kArithOpInputTensorIndex0);
    auto tensor1 = inputs.at(kArithOpInputTensorIndex1);
    auto outTensor = outputs.front();
    MS_ASSERT(tensor0 != nullptr);
    MS_ASSERT(tensor1 != nullptr);
    MS_ASSERT(outTensor != nullptr);
    if (tensor0->GetDataType() != tensor1->GetDataType()) {
      MS_LOGI("All inputs should have same dataType, %d vs %d, node : %s", tensor0->GetDataType(),
              tensor1->GetDataType(), name.c_str());
      return RET_ERROR;
    }
    if (tensor0->GetNDim() == 4 && tensor1->GetNDim() == 4 && tensor0->GetFormat() != tensor1->GetFormat()) {
      MS_LOGE("All inputs should have same format, %d vs %d, node : %s", tensor0->GetFormat(), tensor1->GetFormat(),
              name.c_str());
      return RET_ERROR;
    }

    inShape0 = std::move(tensor0->GetDims());
    inShape1 = std::move(tensor1->GetDims());
    if (inShape0.size() < inShape1.size()) {
      auto fillDimNum = inShape1.size() - inShape0.size();
      inShape0.insert_front(fillDimNum);
    }
    if (inShape0.size() > inShape1.size()) {
      auto fillDimNum = inShape0.size() - inShape1.size();
      inShape1.insert_front(fillDimNum);
    }
    MS_ASSERT(inShape0.size() == inShape1.size());
    broadcasting = !(inShape0 == inShape1);
    outShape.resize(inShape0.size());
    if (broadcasting) {
      for (size_t i = 0; i < inShape0.size(); i++) {
        if (inShape0.at(i) != inShape1.at(i)) {
          if (inShape0.at(i) == 1) {
            outShape.at(i) = inShape1.at(i);
          } else if (inShape1.at(i) == 1) {
            outShape.at(i) = inShape0.at(i);
          } else {
//            std::ostringstream oss;
//            oss << "( ";
//            for (auto &dim : inShape0) {
//              oss << dim << " ";
//            }
//            oss << ") vs ( ";
//            for (auto &dim : inShape1) {
//              oss << dim << " ";
//            }
//            oss << ")";
//            auto inShapeVs = oss.str();
//            MS_LOGE("shapes of input tensors can not be broadCasted, %s, node: %s", inShapeVs.c_str(), name.c_str());
            return RET_ERROR;
          }
        } else {
          outShape.at(i) = inShape1.at(i);
        }
      }
    } else {
      outShape = inShape0;
    }

    outTensor->SetDims(outShape);
    outTensor->SetDataType(tensor0->GetDataType());
    // output format should be equal to the broadcasting dst tensor format
    if (tensor0->GetNDim() >= tensor1->GetNDim()) {
      outTensor->SetFormat(tensor0->GetFormat());
    } else {
      outTensor->SetFormat(tensor1->GetFormat());
    }
    return RET_OK;
  };

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override = 0;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    MS_ASSERT(inputs.size() == kArithOpInputNum);
    MS_ASSERT(outputs.size() == kArithOpOutputNum);
    auto status = PreExecute(inputs, outputs, Format_NCHW);
    if (status != RET_OK) {
      MS_LOGE("PreExecute failed: %d", status);
      return status;
    }
    auto tensor0 = inputs.at(kArithOpInputTensorIndex0);
    auto tensor1 = inputs.at(kArithOpInputTensorIndex1);
    auto outTensor = outputs.front();
    MS_ASSERT(tensor0 != nullptr);
    MS_ASSERT(tensor1 != nullptr);
    MS_ASSERT(outTensor != nullptr);

    MS_ASSERT(tensor0->GetData() != nullptr);
    MS_ASSERT(tensor1->GetData() != nullptr);
    MS_ASSERT(outTensor->GetData() != nullptr);

    if (broadcasting) {
      auto inData0 = std::unique_ptr<T>(new (std::nothrow) T[outTensor->GetShapeSize()]);
      auto inData1 = std::unique_ptr<T>(new (std::nothrow) T[outTensor->GetShapeSize()]);

      TileDimensions(inData0.get(), inData1.get(), *tensor0, *tensor1);
      Calculate(inData0.get(), inData1.get(), outTensor->GetData(), outTensor->GetShapeSize());
    } else {
      Calculate(tensor0->GetData(), tensor1->GetData(), outTensor->GetData(), outTensor->GetShapeSize());
    }
    status = PostExecute(inputs, outputs, Format_NCHW);
    if (status != RET_OK) {
      MS_LOGE("PostExecute failed: %d", status);
      return status;
    }
    return RET_OK;
  };

 protected:
  virtual T ElementCal(T a, T b) = 0;

  void Calculate(void *in0, void *in1, void *out, size_t shapeSize) {
    MS_ASSERT(in0 != nullptr);
    MS_ASSERT(in1 != nullptr);
    MS_ASSERT(out != nullptr);

    auto in0Casted = static_cast<T *>(in0);
    auto in1Casted = static_cast<T *>(in1);
    auto outCasted = static_cast<T *>(out);

    for (size_t i = 0; i < shapeSize; i++) {
      outCasted[i] = ElementCal(in0Casted[i], in1Casted[i]);
    }
  }

  STATUS TileDimensions(T *inData0, T *inData1, const Tensor &tensor0, const Tensor &tensor1) {
    // cal strides
    inStrides0 = ComputeStrides(inShape0);
    inStrides1 = ComputeStrides(inShape1);
    outStrides = ComputeStrides(outShape);
    MS_ASSERT(inShape0.size() == inShape1.size());
    MS_ASSERT(inShape0.size() == outShape.size());
    // cal multiples for tile data
    multiples0.clear();
    multiples1.clear();
    for (size_t i = 0; i < outShape.size(); i++) {
      MS_ASSERT(outShape.at(i) % inShape0.at(i) == 0);
      multiples0.emplace_back(outShape.at(i) / inShape0.at(i));
      MS_ASSERT(outShape.at(i) % inShape1.at(i) == 0);
      multiples1.emplace_back(outShape.at(i) / inShape1.at(i));
    }
    // tile inData0
    inShape = inShape0;
    inStrides = inStrides0;
    multiples = multiples0;
    auto status = TileOneDimension(static_cast<T *>(tensor0.GetData()), inData0, 0);
    if (status != RET_OK) {
      MS_LOGE("Tile inTensor0 failed: %d", status);
      return RET_ERROR;
    }
    // tile inData1
    inShape = inShape1;
    inStrides = inStrides1;
    multiples = multiples1;
    status = TileOneDimension(static_cast<T *>(tensor1.GetData()), inData1, 0);
    if (status != RET_OK) {
      MS_LOGE("Tile inTensor1 failed: %d", status);
      return RET_ERROR;
    }
    return RET_OK;
  }

  STATUS TileOneDimension(T *inData, T *outData, size_t dim) {
    MS_ASSERT(inData != nullptr);
    MS_ASSERT(outData != nullptr);
    size_t srcDimSize = inShape.at(dim);
    if (dim == multiples.size() - 1) {
      auto status = DoCopy(inData, outData, srcDimSize, multiples.at(dim));
      if (status != RET_OK) {
        MS_LOGE("DoCopy failed: %d", status);
      }
      return status;
    }
    for (size_t i = 0; i < srcDimSize; i++) {
      for (size_t j = 0; j < multiples.at(dim); j++) {
        auto status = TileOneDimension(inData + inStrides.at(dim) * i,
                                       outData + outStrides.at(dim) * (i + j * srcDimSize), dim + 1);
        if (status != RET_OK) {
          MS_LOGE("TileOneDimension failed: %d", status);
          return RET_ERROR;
        }
      }
    }
    return RET_OK;
  }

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
  bool broadcasting;
  Vector<int64_t> inShape0;
  Vector<int64_t> inShape1;
  Vector<int64_t> outShape;
  Vector<size_t> inStrides0;
  Vector<size_t> inStrides1;
  Vector<size_t> outStrides;
  Vector<int32_t> multiples0;
  Vector<int32_t> multiples1;
  // for tile
  Vector<int64_t> inShape;
  Vector<size_t> inStrides;
  Vector<int32_t> multiples;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_X86_ARITHMETIC_OP_H_
