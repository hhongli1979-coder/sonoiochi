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

#ifndef MS_OP_CONCAT
#define MS_OP_CONCAT

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"
namespace mindspore {
namespace predict_c {
class OpConcat : public OpBase {
#define kConcatOutputNum 1

 public:
  OpConcat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);

  ~OpConcat() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

 protected:
  QuantType concatQuantType;
  template <typename T>
  STATUS DoConcat(const Vector<Tensor *> &inputs, Tensor *output, int axis) {
    MS_ASSERT(output != nullptr);
    Vector<T *> inDatas;
    for (size_t i = 0; i < inputs.size(); i++) {
      auto inTensor = inputs.at(i);
      MS_ASSERT(inTensor != nullptr);
      void *inData = inTensor->GetData();
      MS_ASSERT(inData != nullptr);
      T *castedInData = static_cast<T *>(inData);
      MS_ASSERT(castedInData != nullptr);
      inDatas.emplace_back(castedInData);
    }
    const auto &inShape = inputs.front()->GetDims();
    Vector<int64_t> outputDims;
    for (size_t i = 0; i < inShape.size(); i++) {
      if (i == axis) {
        int32_t axisDim = 0;
        for (size_t j = 0; j < inputs.size(); j++) {
          axisDim += inputs.at(j)->GetDims().at(i);
        }
        outputDims.push_back(axisDim);
        continue;
      }
      outputDims.push_back(inShape.at(i));
    }
    size_t outShapeSize = 1;
    for (size_t i = 0; i < outputDims.size(); i++) {
      int64_t dim = outputDims[i];
      outShapeSize *= dim;
    }

    void *outData = output->GetData();
    MS_ASSERT(outData != nullptr);
    T *castedOutData = static_cast<T *>(outData);
    MS_ASSERT(castedOutData != nullptr);

    size_t copyBlockTile = 1;
    for (int i = axis + 1; i < inShape.size(); i++) {
      copyBlockTile *= inShape[i];
    }
    Vector<size_t> inCopyBlocks;
    size_t outCopyBlock = 0;
    for (size_t i = 0; i < inputs.size(); i++) {
      inCopyBlocks.emplace_back(copyBlockTile * (inputs.at(i)->GetDims().at(axis)));
      outCopyBlock += inCopyBlocks[inCopyBlocks.size() - 1];
    }

    size_t outIndex = 0;
    while (outIndex < outShapeSize) {
      for (size_t i = 0; i < inDatas.size(); i++) {
        (void)memcpy(castedOutData + outIndex, inDatas.at(i), inCopyBlocks.at(i));
        outIndex += inCopyBlocks.at(i);
        inDatas.at(i) += inCopyBlocks.at(i);
      }
    }
    return RET_OK;
  }

 protected:
  int32_t axis, real_axis_;
  FmkType fmk;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_CONCAT
