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

#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/fp32/arithmetic.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;

namespace mindspore::kernel {
namespace {
constexpr int kArithOpInputNum = 2;
constexpr int kArithOpOutputNum = 1;
}  // namespace

int ArithmeticCPUKernel::Init() {
  auto ret = InferShape();
  return ret;
}

int ArithmeticCPUKernel::InferShape() {
  if (inputs_.size() != kArithOpInputNum) {
    MS_LOG(ERROR) << "The number of input must be " << kArithOpInputNum;
    return -1;
  }
  if (outputs_.size() != kArithOpOutputNum) {
    MS_LOG(ERROR) << "The number of output must be " << kArithOpOutputNum;
    return -1;
  }
  auto tensor0 = inputs_[0];
  auto tensor1 = inputs_[1];
  auto outTensor = outputs_.front();

  MS_ASSERT(tensor0 != nullptr);
  MS_ASSERT(tensor1 != nullptr);
  MS_ASSERT(outTensor != nullptr);

  //  if (tensor0->data_type() != tensor1->data_type()) {
  ////    MS_LOG(ERROR) << "All inputs should have same dataType, " << tensor0->data_type() << " vs " <<
  /// tensor1->data_type() /                  << ", nodeName: " << name;
  //    return -1;
  //  }

  auto inShape0 = tensor0->shape();
  auto inShape1 = tensor1->shape();
  arithmeticParameter_->ndim_ = inShape0.size();

  if (inShape0.size() < inShape1.size()) {
    arithmeticParameter_->ndim_ = inShape1.size();
    auto fillDimNum = inShape1.size() - inShape0.size();
    int j = 0;
    for (int i = 0; i < inShape1.size(); i++) {
      if (i < fillDimNum) {
        arithmeticParameter_->in_shape0_[i] = 1;
      } else {
        arithmeticParameter_->in_shape0_[i] = inShape0[j++];
      }
      arithmeticParameter_->in_shape1_[i] = inShape1[i];
    }
  } else if (inShape0.size() > inShape1.size()) {
    arithmeticParameter_->ndim_ = inShape0.size();
    int j = 0;
    auto fillDimNum = inShape0.size() - inShape1.size();
    for (int i = 0; i < inShape0.size(); i++) {
      if (i < fillDimNum) {
        arithmeticParameter_->in_shape1_[i] = 1;
      } else {
        arithmeticParameter_->in_shape1_[i] = inShape1[j++];
      }
      arithmeticParameter_->in_shape0_[i] = inShape0[i];
    }
  } else {
    for (int i = 0; i < inShape0.size(); i++) {
      arithmeticParameter_->in_shape1_[i] = inShape1[i];
      arithmeticParameter_->in_shape0_[i] = inShape0[i];
    }
  }

  arithmeticParameter_->broadcasting_ = false;
  std::vector<int> out_shape;
  for (size_t i = 0; i < arithmeticParameter_->ndim_; i++) {
    if (arithmeticParameter_->in_shape0_[i] != arithmeticParameter_->in_shape1_[i]) {
      arithmeticParameter_->broadcasting_ = true;

      if (arithmeticParameter_->in_shape0_[i] == 1) {
        arithmeticParameter_->out_shape_[i] = arithmeticParameter_->in_shape1_[i];
      } else if (arithmeticParameter_->in_shape1_[i] == 1) {
        arithmeticParameter_->out_shape_[i] = arithmeticParameter_->in_shape0_[i];
      } else {
        MS_LOG(ERROR) << "shapes of input tensors can not be broadCasted";
        return -1;
      }
    } else {
      arithmeticParameter_->out_shape_[i] = arithmeticParameter_->in_shape0_[i];
    }
    out_shape.push_back(arithmeticParameter_->out_shape_[i]);
  }
  outTensor->set_shape(out_shape);
  outTensor->set_data_type(tensor0->data_type());
  return 0;
}

int ArithmeticCPUKernel::ReSize() { return 0; }

int ArithmeticCPUKernel::Run() {
  auto input0_data = reinterpret_cast<float *>(inputs_[0]->Data());
  auto input1_data1 = reinterpret_cast<float *>(inputs_[1]->Data());
  auto output_data = reinterpret_cast<float *>(outputs_[0]->Data());
  auto element_num = outputs_[0]->ElementsNum();
  if (arithmeticParameter_->broadcasting_) {
    // TODO alloc from alloctor
    auto tile_data0 = new float[element_num];
    auto tile_data1 = new float[element_num];
    int ret = arithmetic_broadcast_run_(input0_data, input1_data1, tile_data0, tile_data1, output_data, element_num,
                                        arithmeticParameter_);
    delete[] tile_data0;
    delete[] tile_data1;
    if (ret != 0) {
      return -1;
    }
  } else {
    if (arithmetic_run_) {
      arithmetic_run_(input0_data, input1_data1, output_data, element_num);
    }
  }
  return 0;
}

kernel::LiteKernel *CpuArithmeticFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                   const std::vector<tensor::Tensor *> &outputs,
                                                   OpParameter *opParameter, const lite::Context *ctx,
                                                   const kernel::KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(opParameter);
  if (opParameter == nullptr) {
    return nullptr;
  }
  auto *kernel = new ArithmeticCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (ret != 0) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Mul, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_Add, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_Sub, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_Div, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_LogicalAnd, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_LogicalOr, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_Maximum, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_Minimum, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_FloorDiv, CpuArithmeticFp32KernelCreator)
REG_KERNEL(kCPU, PrimitiveType_FloorMod, CpuArithmeticFp32KernelCreator)
}  // namespace mindspore::kernel
