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

#include "src/backend/arm/fp32/matmul.h"
#include <vector>
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/fp32/gemm.h"

#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_MatMul;

namespace mindspore::kernel {

int MatmulCPUKernel::InferShape() { 

  auto matmul_param = (MatMulParameter*)opParameter;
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

  if(trans_b) {
    dim_n_ = mat_b_shape[0];
  }
  else {
    dim_n_ = mat_b_shape[1];
  }

  //dim_n_ = mat_c_shape[1];
  std::vector<int> out_shape(2);
  
  out_shape.at(0) = dim_m_;
  out_shape.at(1) = dim_n_;

  mat_c_tensor->set_shape(out_shape);
  mat_c_tensor->set_data_type(mat_a_tensor->data_type());

  return 0;
}
int MatmulCPUKernel::ReSize() { return RET_OK; }


int MatmulCPUKernel::Run() { 

  auto matmul_param = (MatMulParameter*)opParameter;
  
  if (inputs_.size() < 2 || outputs_.empty()) {
    MS_LOG(ERROR) << "matmul error input output size!";
  }
  int lda = dim_m_;
  if (!matmul_param->a_transpose_) {
    lda = dim_k_;
  }
  int ldb = dim_k_;
  if (!matmul_param->b_transpose_) {
    ldb = dim_n_;
  }
  auto input_a = reinterpret_cast<float *>(inputs_[0]->Data());
  auto input_b = reinterpret_cast<float *>(inputs_[1]->Data());
  auto output = reinterpret_cast<float *>(outputs_[0]->Data());
  (void)gemm(matmul_param->a_transpose_, matmul_param->b_transpose_,
    dim_m_, dim_n_, dim_k_, 1.f, input_a, lda, input_b, ldb, 0.f, output, dim_n_);
  return 0; 
  }

int MatmulCPUKernel::Init() { return RET_OK; }

kernel::LiteKernel *CpuMatmulFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(desc.type == schema::PrimitiveType_MatMul);
  auto *kernel = new (std::nothrow) MatmulCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name_
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }

  ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_MatMul, CpuMatmulFp32KernelCreator)
}  // namespace mindspore::kernel
