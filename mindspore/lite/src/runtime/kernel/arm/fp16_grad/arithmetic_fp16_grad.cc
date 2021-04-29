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

#include "src/runtime/kernel/arm/fp16_grad/arithmetic_fp16_grad.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "nnacl/fp16_grad/reduce_grad.h"
#include "nnacl/fp16_grad/arithmetic_grad.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {

int ArithmeticGradCPUKernelFp16::Init() {
  auto dx1 = out_tensors_[0];
  auto dx2 = out_tensors_[1];

  MS_ASSERT(dx1 != nullptr);
  MS_ASSERT(dx2 != nullptr);

  if ((Type() == PrimitiveType_MulGrad) || (Type() == PrimitiveType_DivGrad)) {
    if (dx1->ElementsNum() < dx2->ElementsNum()) {
      if (Type() == PrimitiveType_MulGrad)
        arithmetic_grad_ = &ArithmeticGradCPUKernelFp16::ArithmeticGradMul2L;
      else if (Type() == PrimitiveType_DivGrad)
        arithmetic_grad_ = &ArithmeticGradCPUKernelFp16::ArithmeticGradDiv2L;
    } else if (dx2->ElementsNum() < dx1->ElementsNum()) {
      if (Type() == PrimitiveType_MulGrad)
        arithmetic_grad_ = &ArithmeticGradCPUKernelFp16::ArithmeticGradMul1L;
      else if (Type() == PrimitiveType_DivGrad)
        arithmetic_grad_ = &ArithmeticGradCPUKernelFp16::ArithmeticGradDiv1L;
    }

    tile_data0 = new (std::nothrow) float16_t[in_tensors_.at(0)->ElementsNum()];
    if (tile_data0 == nullptr) {
      MS_LOG(ERROR) << "new data0 fail!";
      return RET_ERROR;
    }
    tile_data1 = new (std::nothrow) float16_t[in_tensors_.at(0)->ElementsNum()];
    if (tile_data1 == nullptr) {
      MS_LOG(ERROR) << "new data1 fail!";
      return RET_ERROR;
    }

    if (Type() == PrimitiveType_DivGrad) {
      tile_data2 = new (std::nothrow) float16_t[in_tensors_.at(0)->ElementsNum()];
      if (tile_data2 == nullptr) {
        MS_LOG(ERROR) << "new data2 fail!";
        return RET_ERROR;
      }
    }
  }

  return RET_OK;
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradAdd(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                int dx2_size) {
  if (dx1_size == dy_size) {
    memcpy(dx1, dy, dy_size * sizeof(float16_t));
  } else {
    ReduceSumByAxesFp16(dy, arithmeticParameter_->out_shape_, dx1, arithmeticParameter_->in_shape0_,
                    arithmeticParameter_->ndim_);
  }
  if (dx2_size == dy_size) {
    memcpy(dx2, dy, dy_size * sizeof(float16_t));
  } else {
    ReduceSumByAxesFp16(dy, arithmeticParameter_->out_shape_, dx2, arithmeticParameter_->in_shape1_,
                    arithmeticParameter_->ndim_);
  }
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradSub(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                int dx2_size) {
  if (dx1_size == dy_size) {
    memcpy(dx1, dy, dy_size * sizeof(float16_t));
  } else {
    ReduceSumByAxesFp16(dy, arithmeticParameter_->out_shape_, dx1, arithmeticParameter_->in_shape0_,
                    arithmeticParameter_->ndim_);
  }
  if (dx2_size == dy_size) {
    for (int i = 0; i < dx2_size; i++) {
      dx2[i] = -dy[i];
    }
  } else {
    ReduceSumByAxesFp16(dy, arithmeticParameter_->out_shape_, dx2, arithmeticParameter_->in_shape1_,
                    arithmeticParameter_->ndim_);
    for (int i = 0; i < dx2_size; i++) {
      dx2[i] = -dx2[i];
    }
  }
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradMul(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                int dx2_size) {
  auto x1_data = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  auto x2_data = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());
  ElementMulFp16(dy, x1_data, dx2, dy_size);
  ElementMulFp16(dy, x2_data, dx1, dy_size);
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradMul1L(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                  int dx2_size) {
  auto x1_data = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  auto x2_data = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());
  ElementMulFp16(dy, x1_data, tile_data0, dy_size);
  ReduceSumByAxesFp16(tile_data0, arithmeticParameter_->in_shape0_, dx2, arithmeticParameter_->in_shape1_,
                  arithmeticParameter_->ndim_);

  BroadcastMulFp16(dy, x2_data, tile_data0, tile_data1, dx1, dy_size, arithmeticParameter_);  // broadcast directly to dx1
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradMul2L(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                  int dx2_size) {
  auto x1_data = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  auto x2_data = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());
  ElementMulFp16(dy, x2_data, tile_data0, dy_size);
  ReduceSumByAxesFp16(tile_data0, arithmeticParameter_->in_shape0_, dx1, arithmeticParameter_->in_shape1_,
                  arithmeticParameter_->ndim_);

  BroadcastMulFp16(dy, x1_data, tile_data0, tile_data1, dx2, dy_size, arithmeticParameter_);  // broadcast directly to dx2
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradDiv(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                int dx2_size) {
  auto x1 = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  auto x2 = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());
  ElementDivFp16(dy, x2, dx1, dy_size);
  ElementMulAndDivNegSquareFp16(dy, x1, x2, dx2, dy_size);
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradDiv1L(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                  int dx2_size) {
  auto x1_data = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  auto x2_data = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());

  ElementMulFp16(x2_data, x2_data, dx2, dx2_size);
  ElementMulFp16(x1_data, dy, dx1, dy_size);  // use dx1 buffer
  BroadcastDivFp16(dx1, dx2, tile_data0, tile_data1, tile_data2, dy_size,
               arithmeticParameter_);  // broadcast directly to dx1
  ReduceSumByAxesFp16(tile_data2, arithmeticParameter_->in_shape0_, dx2, arithmeticParameter_->in_shape1_,
                  arithmeticParameter_->ndim_);
  for (int i = 0; i < dx2_size; i++) {
    dx2[i] = -dx2[i];
  }

  // broadcasting x2
  BroadcastDivFp16(dy, x2_data, tile_data0, tile_data1, dx1, dy_size, arithmeticParameter_);  // broadcast directly to dx1
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradDiv2L(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                  int dx2_size) {
  auto x1_data = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  auto x2_data = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());

  // dx1 = dy/x2
  ElementDivFp16(dy, x2_data, tile_data0, dy_size);  // first multiply into temp
  ReduceSumByAxesFp16(tile_data0, arithmeticParameter_->in_shape0_, dx1, arithmeticParameter_->in_shape1_,
                  arithmeticParameter_->ndim_);

  // dx2 = -dy*x1/(x2*x2)
  BroadcastMulFp16(dy, x1_data, tile_data0, tile_data1, tile_data2, dy_size, arithmeticParameter_);  // broadcast numerator
  ElementDivNegSquareFp16(tile_data2, x2_data, dx2, dy_size);
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradMaximum(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                    int dx2_size) {
  auto x1 = reinterpret_cast<float16_t *>(in_tensors_[0]->data_c());
  auto x2 = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  dy = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());

  MaximumByAxesFp16(x1, x2, dy, arithmeticParameter_->in_shape0_, arithmeticParameter_->in_shape1_,
                arithmeticParameter_->out_shape_, dx1, dx2, arithmeticParameter_->ndim_);
}

void ArithmeticGradCPUKernelFp16::ArithmeticGradMinimum(float16_t *dy, int dy_size, float16_t *dx1, int dx1_size, float16_t *dx2,
                                                    int dx2_size) {
  auto x1 = reinterpret_cast<float16_t *>(in_tensors_[0]->data_c());
  auto x2 = reinterpret_cast<float16_t *>(in_tensors_[1]->data_c());
  dy = reinterpret_cast<float16_t *>(in_tensors_[2]->data_c());

  MinimumByAxesFp16(x1, x2, dy, arithmeticParameter_->in_shape0_, arithmeticParameter_->in_shape1_,
                arithmeticParameter_->out_shape_, dx1, dx2, arithmeticParameter_->ndim_);
}

int ArithmeticGradCPUKernelFp16::ReSize() { return RET_OK; }

int ArithmeticGradCPUKernelFp16::Execute(int task_id) {
  auto dy = reinterpret_cast<float16_t *>(in_tensors_[0]->data_c());
  auto dx1 = reinterpret_cast<float16_t *>(out_tensors_[0]->data_c());
  auto dx2 = reinterpret_cast<float16_t *>(out_tensors_[1]->data_c());

  size_t dy_size = in_tensors_.at(0)->ElementsNum();
  size_t dx1_size = out_tensors_.at(0)->ElementsNum();
  size_t dx2_size = out_tensors_.at(1)->ElementsNum();
  (this->*arithmetic_grad_)(dy, dy_size, dx1, dx1_size, dx2, dx2_size);
  return RET_OK;
}

int ArithmeticGradRunFp16(void *cdata, int task_id) {
  MS_ASSERT(cdata != nullptr);
  auto Arithmetic_kernel = reinterpret_cast<ArithmeticGradCPUKernelFp16 *>(cdata);
  auto error_code = Arithmetic_kernel->Execute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "ArithmeticGradRunFp16 error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int ArithmeticGradCPUKernelFp16::Run() {
  int error_code = ParallelLaunch(static_cast<const lite::InnerContext *>(this->context_)->thread_pool_, ArithmeticGradRunFp16, this, 1);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Arithmetic Grad function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}


REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_MulGrad, LiteKernelCreator<ArithmeticGradCPUKernelFp16>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_AddGrad, LiteKernelCreator<ArithmeticGradCPUKernelFp16>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_SubGrad, LiteKernelCreator<ArithmeticGradCPUKernelFp16>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_DivGrad, LiteKernelCreator<ArithmeticGradCPUKernelFp16>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_MaximumGrad, LiteKernelCreator<ArithmeticGradCPUKernelFp16>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_MinimumGrad, LiteKernelCreator<ArithmeticGradCPUKernelFp16>)
}  // namespace mindspore::kernel
