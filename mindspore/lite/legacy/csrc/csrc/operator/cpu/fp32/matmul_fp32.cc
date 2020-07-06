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

#include "matmul_fp32.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {

int DoInitTensorARun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto op = (MatMulFp32 *)cdata;
  op->DoInitTensorA(task_id);
  return RET_OK;
}

int DoPostTransRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto op = (MatMulFp32 *)cdata;
  op->DoPostTrans(task_id);
  return RET_OK;
}

int DoMatmulRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto op = (MatMulFp32 *)cdata;
  op->DoMatmul(task_id);
  return RET_OK;
}

MatMulFp32::MatMulFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc)
    : OpMatMul(inputs, outputs, opDef, ctx, desc) {
  thread_count_ = ctx->threadNum;
}

void MatMulFp32::ClearT() {
  if (BT != nullptr) {
    delete BT;
    BT = nullptr;
  }
  for (int i = 0; i < thread_count_; i++) {
    auto at = ATs[i];
    if (at != nullptr) {
      delete at;
      at = nullptr;
    }
    auto ct = CTs[i];
    if (ct != nullptr) {
      delete ct;
      ct = nullptr;
    }
  }
}

MatMulFp32::~MatMulFp32() { ClearT(); }

int MatMulFp32::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  ClearT();
  Init(inputs, outputs);
  return RET_OK;
}

int MatMulFp32::DoMatmul(int task_id) {
  auto at = ATs[task_id];
  auto ct = CTs[task_id];

  std::unique_ptr<MatrixMultiply> computor(new MatrixMultiply(0));
  computor->doMatrixMultiplication(at, BT, ct, false);
  return RET_OK;
}

int MatMulFp32::DoPostTrans(int task_id) {
  auto ct = CTs[task_id];
  int cur_e = (ct->GetDims())[1];
  int off_e = 0;
  for (int i = 0; i < task_id; i++) {
    off_e += (ATs[i]->GetDims())[1];
  }

  auto c_ptr = c_dst_ptr_ + off_e * h;
  NC4HW4ToNHWC((float *)ct->GetData(), c_ptr, cur_e, 1, h, 0, 1);

  return RET_OK;
}

int MatMulFp32::DoInitTensorA(int task_id) {
  auto at = ATs[task_id];
  int cur_e = (at->GetDims())[1];
  int off_e = 0;
  for (int i = 0; i < task_id; i++) {
    off_e += (ATs[i]->GetDims())[1];
  }

  auto a_ptr = a_src_ptr_ + off_e * l;
  if (transposeA) {
    MSPackC4((float *)at->GetData(), a_ptr, cur_e, l);
  } else {
    NHWCToNC4HW4(a_ptr, (float *)at->GetData(), cur_e, 1, l, 0, 1);
  }

  return RET_OK;
}

int MatMulFp32::InitTensorA(const Tensor *A) {
  if (A_const) {
    return RET_OK;
  }

  a_src_ptr_ = (float *)A->GetData();
  LiteBackendParallelLaunch(DoInitTensorARun, this, thread_count_);

  return RET_OK;
}

int MatMulFp32::InitTensorB(const Tensor *B) {
  if (B_const) {
    return RET_OK;
  }

  auto BPtr = (float *)B->GetData();
  if (BPtr == nullptr) {
    return RET_ERROR;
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

  if (transposeB) {
    MSPackC4(BTempPtr, BPtr, l, h);
  } else {
    NHWCToNC4HW4(BPtr, BTempPtr, l, 1, h, 0, 1);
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

  return RET_OK;
}

int MatMulFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto A = inputs[0];
  auto B = inputs[1];
  auto C = outputs[0];

  MS_ASSERT(A->GetNDim() == 2);
  MS_ASSERT(B->GetNDim() == 2);

  auto w0 = (A->GetDims())[1];
  auto h0 = (A->GetDims())[0];
  e = (C->GetDims())[0];
  h = (C->GetDims())[1];
  l = transposeA ? h0 : w0;

  thread_count_ = MSMIN(thread_count_, e);

  BT = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), UP_DIV(l, 4), 16}, Format_NCHW, nullptr);
  BT->MallocData();

  int et = e / thread_count_;
  for (int i = 0; i < thread_count_; i++) {
    int cur_e = (i == thread_count_ - 1) ? (e - et * i) : et;

    Tensor *at = new Tensor(DataType_DT_FLOAT, {UP_DIV(l, 4), cur_e, 4}, Format_NCHW, nullptr);
    at->MallocData();
    ATs.push_back(at);

    Tensor *ct = new Tensor(DataType_DT_FLOAT, {UP_DIV(h, 4), cur_e, 4}, Format_NCHW, nullptr);
    ct->MallocData();
    CTs.push_back(ct);
  }

  if (A->GetData() != nullptr) {
    InitTensorA(A);
    A_const = true;
  }

  if (B->GetData() != nullptr) {
    InitTensorB(B);
    B_const = true;
  }

  return RET_OK;
}

int MatMulFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto A = inputs[0];
  auto B = inputs[1];
  auto C = outputs[0];

  InitTensorA(A);
  InitTensorB(B);

  LiteBackendParallelLaunch(DoMatmulRun, this, thread_count_);

  c_dst_ptr_ = (float *)C->GetData();
  LiteBackendParallelLaunch(DoPostTransRun, this, thread_count_);
  return RET_OK;
}

}  // namespace predict_c
}  // namespace mindspore
