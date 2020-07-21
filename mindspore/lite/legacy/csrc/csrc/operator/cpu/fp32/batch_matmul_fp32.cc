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

#include "batch_matmul_fp32.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
BatchMatMulFp32::BatchMatMulFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                 const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBatchMatMul(inputs, outputs, opDef, ctx, desc) {}

BatchMatMulFp32::~BatchMatMulFp32() {
  if (AT != nullptr) {
    delete AT;
    AT = nullptr;
  }
  if (BT != nullptr) {
    delete BT;
    BT = nullptr;
  }
  if (CT != nullptr) {
    delete CT;
    CT = nullptr;
  }
}

int BatchMatMulFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  const Tensor *A = inputs[0];
  const Tensor *B = inputs[1];
  Tensor *C = outputs[0];

  MS_ASSERT(A->GetNDim() > 2);
  MS_ASSERT(B->GetNDim() > 2);

  auto BDims = B->GetDims();
  int BDimsSize = BDims.size();

  auto ADims = A->GetDims();
  int ADimsSize = ADims.size();
  auto w0 = ADims.at(ADimsSize - 1);
  auto h0 = ADims.at(ADimsSize - 2);

  auto CDims = C->GetDims();
  int CDimsSize = CDims.size();
  e = CDims.at(CDimsSize - 2);
  h = CDims.at(CDimsSize - 1);
  l = w0;

  if (transposeA) {
    l = h0;
  }

  AT = new Tensor(DataType_DT_FLOAT, {UP_DIV(l, 4), e, 4}, Format_NCHW, nullptr);
  BT = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), UP_DIV(l, 4), 16}, Format_NCHW, nullptr);
  CT = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), e, 4}, Format_NCHW, nullptr);
  AT->MallocData();
  BT->MallocData();
  CT->MallocData();

  int tmpBatch = 1;
  for (int i = 0; i < CDims.size() - 2; ++i) {
    tmpBatch *= CDims[i];
  }
  batch = tmpBatch;

  input0Stride = A->Stride(ADimsSize - 3);
  input1Stride = B->Stride(BDimsSize - 3);
  outputStride = C->Stride(CDimsSize - 3);

  return RET_OK;
}

int BatchMatMulFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto APtr = (float *)inputs[0]->GetData();
  auto BPtr = (float *)inputs[1]->GetData();
  auto CPtr = (float *)outputs[0]->GetData();

  for (int i = 0; i < batch; ++i) {
    if (!transposeA) {
      NHWCToNC4HW4(APtr + i * input0Stride, (float *)AT->GetData(), e, 1, l, 0, 1);
    } else {
      MSPackC4((float *)AT->GetData(), APtr + i * input0Stride, e, l);
    }

    Tensor *BTemp = nullptr;
    if (l % 4 != 0) {
      BTemp = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), l, 4}, Format_NCHW, nullptr);
      BTemp->MallocData();
    }

    auto BTPtr = (float *)BT->GetData();
    float *BTempPtr = BTPtr;
    if (l % 4 != 0) {
      BTempPtr = (float *)BTemp->GetData();
    }

    if (!transposeB) {
      NHWCToNC4HW4(BPtr + i * input1Stride, BTempPtr, l, 1, h, 0, 1);
    } else {
      MSPackC4(BTempPtr, BPtr + i * input1Stride, l, h);
    }

    if (l % 4 != 0) {
      auto hC4 = UP_DIV(h, 4);
      auto lC4 = UP_DIV(l, 4);
      for (int y = 0; y < hC4; ++y) {
        auto dst = BTPtr + 16 * lC4 * y;
        auto src = BTempPtr + 4 * l * y;
        (void)memcpy(dst, src, 4 * l * sizeof(float));
        (void)memset(dst + 4 * l, 0, (lC4 * 4 - l) * sizeof(float));
      };
    }

    if (BTemp != nullptr) {
      delete BTemp;
      BTemp = nullptr;
    }

    std::unique_ptr<MatrixMultiply> computor(new MatrixMultiply(0));
    computor->doMatrixMultiplication(AT, BT, CT, false);
    NC4HW4ToNHWC((float *)CT->GetData(), CPtr + i * outputStride, e, 1, h, 0, 1);
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
