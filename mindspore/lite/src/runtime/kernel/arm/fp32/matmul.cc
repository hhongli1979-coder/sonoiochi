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

#include "src/runtime/kernel/arm/fp32/matmul.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/runtime/runtime_api.h"
#include "src/runtime/kernel/arm/opclib/fp32/gemm.h"
#include "src/runtime/kernel/arm/opclib/fp32/matmul.h"
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
MatmulCPUKernel::~MatmulCPUKernel() {
  ctx_->allocator->Free(a_c8_ptr_);
  ctx_->allocator->Free(b_r8_ptr_);
  ctx_->allocator->Free(c_r8x8_ptr_);
}

int MatmulCPUKernel::Init() {
  auto matmul_param = reinterpret_cast<MatMulParameter *>(opParameter);
  auto mat_a_tensor = inputs_.at(0);
  MS_ASSERT(mat_a_tensor != nullptr);
  auto mat_b_tensor = inputs_.at(1);
  MS_ASSERT(mat_b_tensor != nullptr);
  auto mat_c_tensor = outputs_.at(0);
  MS_ASSERT(mat_c_tensor != nullptr);

  std::vector<int> mat_a_shape = mat_a_tensor->shape();
  std::vector<int> mat_b_shape = mat_b_tensor->shape();
  std::vector<int> mat_c_shape = mat_c_tensor->shape();

  if (mat_a_shape.size() != 2 || mat_b_shape.size() != 2 || mat_c_shape.size() != 2) {
    MS_LOG(ERROR) << "matmul invalid input size";
  }
  bool trans_a = matmul_param->a_transpose_;
  bool trans_b = matmul_param->b_transpose_;

  // M - number of rows of matrix a
  // N - number of cols of matrix b
  // K - number of cols of matrix a
  if (trans_a) {
    dim_m_ = mat_a_shape[1];
    dim_k_ = mat_a_shape[0];
  } else {
    dim_m_ = mat_a_shape[0];
    dim_k_ = mat_a_shape[1];
  }

  if (trans_b) {
    dim_n_ = mat_b_shape[0];
  } else {
    dim_n_ = mat_b_shape[1];
  }

  // dim_n_ = mat_c_shape[1];
  std::vector<int> out_shape(2);

  out_shape.at(0) = dim_m_;
  out_shape.at(1) = dim_n_;

  mat_c_tensor->set_shape(out_shape);
  mat_c_tensor->set_data_type(mat_a_tensor->data_type());

  return 0;
}
int MatmulCPUKernel::ReSize() { return RET_OK; }

int MatmulCPUKernel::Init() {
  int batch = 1;
  auto x_shape = inputs_[0]->shape();
  auto o_shape = outputs_[0]->shape();
  for (int i = 0; i < x_shape.size() - 2; ++i) {
    batch *= x_shape[i];
  }
  params_->batch = batch;
  params_->row_ = o_shape[o_shape.size() - 2];
  params_->col_ = o_shape[o_shape.size() - 1];
  params_->deep_ = params_->a_transpose_ ? x_shape[x_shape.size() - 2] : x_shape[x_shape.size() - 1];
  params_->row_8_ = UP_ROUND(params_->row_, 8);
  params_->col_8_ = UP_ROUND(params_->col_, 8);
  thread_count_ = MSMIN(thread_count_, UP_DIV(params_->col_8_, 8));
  thread_stride_ = UP_DIV(UP_DIV(params_->col_8_, 8), thread_count_);

  a_c8_ptr_ = reinterpret_cast<float *>(ctx_->allocator->Malloc(params_->row_8_ * params_->deep_ * sizeof(float)));
  if (!a_c8_ptr_) {
    return RET_MEMORY_FAILED;
  }
  memset(a_c8_ptr_, 0, params_->row_8_ * params_->deep_ * sizeof(float));
  b_r8_ptr_ = reinterpret_cast<float *>(ctx_->allocator->Malloc(params_->col_8_ * params_->deep_ * sizeof(float)));
  if (!b_r8_ptr_) {
    return RET_MEMORY_FAILED;
  }
  memset(b_r8_ptr_, 0, params_->col_8_ * params_->deep_ * sizeof(float));
  c_r8x8_ptr_ = reinterpret_cast<float *>(ctx_->allocator->Malloc(params_->row_8_ * params_->col_8_ * sizeof(float)));
  if (!c_r8x8_ptr_) {
    return RET_MEMORY_FAILED;
  }
  memset(c_r8x8_ptr_, 0, params_->row_8_ * params_->col_8_ * sizeof(float));
  return RET_OK;
}

int MatmulCPUKernel::RunImpl(int task_id) {
  int cur_oc = MSMIN(thread_stride_, UP_DIV(params_->col_8_, 8) - task_id * thread_stride_);
  if (cur_oc <= 0) {
    return RET_OK;
  }
  auto cur_b = b_r8_ptr_ + task_id * thread_stride_ * C8NUM * params_->deep_;
  auto cur_c = c_r8x8_ptr_ + task_id * thread_stride_ * C8NUM * params_->row_8_;
  MatMul(a_c8_ptr_, cur_b, cur_c, NULL, ActType_No, params_->deep_, params_->row_8_, cur_oc * 8);
  return RET_OK;
}

int MatmulFloatRun(int task_id, LiteParallelGroupEnv *penv, void *cdata) {
  auto op = reinterpret_cast<MatmulCPUKernel *>(cdata);
  auto error_code = op->RunImpl(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "MatmulFp32Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int MatmulCPUKernel::Run() {
  auto a_ptr = reinterpret_cast<float *>(inputs_[0]->Data());
  auto b_ptr = reinterpret_cast<float *>(inputs_[1]->Data());
  auto c_ptr = reinterpret_cast<float *>(outputs_[0]->Data());
  auto a_stride = params_->row_ * params_->deep_;
  auto b_stride = params_->deep_ * params_->col_;
  auto c_stride = params_->row_ * params_->col_;
  for (int i = 0; i < params_->batch; ++i) {
    auto cur_a_ptr = a_ptr + i * a_stride;
    auto cur_b_ptr = b_ptr + i * b_stride;
    auto cur_c_ptr = c_ptr + i * c_stride;
    if (params_->a_transpose_) {
      RowMajor2Row8Major(cur_a_ptr, a_c8_ptr_, params_->deep_, params_->row_);
    } else {
      RowMajor2Col8Major(cur_a_ptr, a_c8_ptr_, params_->row_, params_->deep_);
    }
    if (params_->b_transpose_) {
      RowMajor2Col8Major(cur_b_ptr, b_r8_ptr_, params_->col_, params_->deep_);
    } else {
      RowMajor2Row8Major(cur_b_ptr, b_r8_ptr_, params_->deep_, params_->col_);
    }
    LiteBackendParallelLaunch(MatmulFloatRun, this, thread_count_);
    Row8x8Major2RowMajor(c_r8x8_ptr_, cur_c_ptr, params_->row_, params_->col_);
  }
  return RET_OK;
}
}  // namespace mindspore::kernel
