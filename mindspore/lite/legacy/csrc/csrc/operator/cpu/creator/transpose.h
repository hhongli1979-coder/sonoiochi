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

#ifndef MS_OP_TRANSPOSE_H
#define MS_OP_TRANSPOSE_H

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
#define kTransposeInputNum 1
#define kTransposeOutputNum 1

class OpTranspose : public OpBase {
 public:
  OpTranspose(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
              const InnerContext *ctx, const OpDesc &desc);
  ~OpTranspose() override = default;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

 protected:
  template <typename T>
  void DoTranspose(const Tensor &inTensor, Tensor *outTensor) {
    MS_ASSERT(outTensor != nullptr);
    auto *inData = static_cast<T *>(inTensor.GetData());
    auto *outData = static_cast<T *>(outTensor->GetData());
    MS_ASSERT(inData != nullptr);
    MS_ASSERT(outData != nullptr);
    auto shape = inTensor.GetDims();

    // check if transpose is needed
    bool needTranspose = false;
    for (int i = 1; i < perm.size(); i++) {
      if (perm[i] - perm[i - 1] != 1) {
        needTranspose = true;
        break;
      }
    }
    if (!needTranspose) {
      (void)memcpy(outData, inData, inTensor.GetDataSize());
      return;
    }

    if (shape.size() == 2) {
      MS_ASSERT(perm.size() == 2);
      const int stride0 = inTensor.Stride(perm[0]);
      const int stride1 = inTensor.Stride(perm[1]);
      const int output0 = outTensor->GetDims()[0];
      const int output1 = outTensor->GetDims()[1];
      for (int i = 0; i < output0; i++) {
        for (int j = 0; j < output1; j++) {
          outData[i * output1 + j] = inData[i * stride0 + j * stride1];
        }
      }
    } else if (shape.size() == 3) {
      MS_ASSERT(perm.size() == 3);
      const int stride0 = inTensor.Stride(perm[0]);
      const int stride1 = inTensor.Stride(perm[1]);
      const int stride2 = inTensor.Stride(perm[2]);

      const int output0 = outTensor->GetDims()[0];
      const int output1 = outTensor->GetDims()[1];
      const int output2 = outTensor->GetDims()[2];
      const int outStride0 = outTensor->Stride(0);
      const int outStride1 = outTensor->Stride(1);

      for (int i = 0; i < output0; i++) {
        for (int j = 0; j < output1; j++) {
          for (int k = 0; k < output2; k++) {
            outData[i * outStride0 + j * outStride1 + k] = inData[i * stride0 + j * stride1 + k * stride2];
          }
        }
      }
    } else if (shape.size() == 4) {
      MS_ASSERT(perm.size() == 4);
      const int stride0 = inTensor.Stride(perm[0]);
      const int stride1 = inTensor.Stride(perm[1]);
      const int stride2 = inTensor.Stride(perm[2]);
      const int stride3 = inTensor.Stride(perm[3]);

      const int output0 = outTensor->GetDims()[0];
      const int output1 = outTensor->GetDims()[1];
      const int output2 = outTensor->GetDims()[2];
      const int output3 = outTensor->GetDims()[3];
      const int outStride0 = outTensor->Stride(0);
      const int outStride1 = outTensor->Stride(1);
      const int outStride2 = outTensor->Stride(2);

      for (int i = 0; i < output0; i++) {
        for (int j = 0; j < output1; j++) {
          for (int k = 0; k < output2; k++) {
            for (int m = 0; m < output3; m++) {
              outData[i * outStride0 + j * outStride1 + k * outStride2 + m] =
                inData[i * stride0 + j * stride1 + k * stride2 + m * stride3];
            }
          }
        }
      }
    }
  }

 protected:
  bool conjugate = false;
  Vector<size_t> perm;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_TRANSPOSE_H
