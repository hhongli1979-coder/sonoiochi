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

#include "fullyconnect_fp32.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
FullyConnectFp32::FullyConnectFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                   const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpFullConnection(inputs, outputs, opDef, ctx, desc) {}

FullyConnectFp32::~FullyConnectFp32() {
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

int FullyConnectFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  const Tensor *A = inputs[0];
  MS_ASSERT(A->GetNDim() == 2 || A->GetNDim() == 4);
  auto ADims = A->GetDims();
  if (ADims.size() == 4) {
    l = ADims.at(1) * ADims.at(2) * ADims.at(3);
  } else {
    l = ADims.at(1);
  }

  const Tensor *B = inputs[1];
  MS_ASSERT(B->GetNDim() == 2);
  auto BPtr = (float *)B->GetData();

  Tensor *C = outputs[0];
  auto CDims = C->GetDims();
  e = CDims.at(0);
  h = CDims.at(1);

  AT = new Tensor(DataType_DT_FLOAT, {UP_DIV(l, 4), e, 4}, Format_NCHW, nullptr);
  BT = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), UP_DIV(l, 4), 16}, Format_NCHW, nullptr);
  CT = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), e, 4}, Format_NCHW, nullptr);
  AT->MallocData();
  BT->MallocData();
  CT->MallocData();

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
  MSPackC4(BTempPtr, BPtr, l, h);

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
  return RET_OK;
}

int FullyConnectFp32::PostExecute(const Tensor *bias, const Tensor *output) {
  if (bias == nullptr || output == nullptr) {
    return RET_ERROR;
  }
  auto outputPtr = (float *)output->GetData();
  auto biasPtr = (float *)bias->GetData();
  auto unit = output->GetDims()[0];
  auto channel = output->GetDims()[1];

  for (int i = 0; i < channel; i++) {
    for (int j = 0; j < unit; j++) {
      outputPtr[i * unit + j] = outputPtr[i * unit + j] + biasPtr[i];
    }
  }

  return RET_OK;
}

int FullyConnectFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = PreExecute(inputs, outputs, Format_NCHW);
  if (ret != RET_OK) {
    MS_LOGE("OpCaffeBatchNorm PreExecute failed.");
  }

  auto APtr = (float *)inputs[0]->GetData();
  NHWCToNC4HW4(APtr, (float *)AT->GetData(), e, 1, l, 0, 1);

  std::unique_ptr<MatrixMultiply> computor(new MatrixMultiply(0));
  computor->doMatrixMultiplication(AT, BT, CT, false);

  NC4HW4ToNHWC((float *)CT->GetData(), (float *)outputs[0]->GetData(), e, 1, h, 0, 1);
  if (hasBias) {
    PostExecute(inputs[2], outputs[0]);
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
