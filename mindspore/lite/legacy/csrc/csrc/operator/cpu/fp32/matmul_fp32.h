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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_MATMUL_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_MATMUL_FP32_H_

#include <float.h>
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/creator/matmul.h"
#include "csrc/operator/cpu/common/matrix_multiplication.h"
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_float4.h"

namespace mindspore {
namespace predict_c {
class MatMulFp32 : public OpMatMul {
 public:
  MatMulFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
             const InnerContext *ctx, const OpDesc &desc);
  ~MatMulFp32() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 public:
  int DoInitTensorA(int task_id);
  int DoMatmul(int task_id);
  int DoPostTrans(int task_id);

 private:
  void ClearT();
  int InitTensorA(const Tensor *A);
  int InitTensorB(const Tensor *B);

 private:
  int thread_count_;
  int e, h, l;
  bool A_const = false, B_const = false;
  Vector<Tensor *> ATs, CTs;
  Tensor *BT;
  float *a_src_ptr_, *c_dst_ptr_;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_MATMUL_FP32_H_
