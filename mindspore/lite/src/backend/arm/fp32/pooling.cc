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

#include "src/backend/arm/fp32/pooling.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
using mindspore::schema::PrimitiveType_Pooling;

namespace mindspore::kernel {
int PoolingCPUKernel::TfPadding(int input_w, int input_h, int &output_w, int &output_h) {
  auto stride_w = ((PoolingParameter *)opParameter)->stride_w_;
  auto stride_h = ((PoolingParameter *)opParameter)->stride_h_;
  auto window_w = ((PoolingParameter *)opParameter)->window_w_;
  auto window_h = ((PoolingParameter *)opParameter)->window_h_;
  auto pad_up = ((PoolingParameter *)opParameter)->pad_u_;
  auto pad_down = ((PoolingParameter *)opParameter)->pad_d_;
  auto pad_left = ((PoolingParameter *)opParameter)->pad_l_;
  auto pad_right = ((PoolingParameter *)opParameter)->pad_r_;
  if (((PoolingParameter *)opParameter)->pad_mode_ == "pad_same") {
    output_w = ceil(input_w / stride_w);
    output_h = ceil(input_h / stride_h);
  } else {
    output_w = ceil((input_w + pad_left + pad_right - window_w + 1) / stride_w);
    output_h = ceil((input_h + pad_up + pad_down - window_h + 1) / stride_h);
  }
  return 0;
}

int PoolingCPUKernel::CaffePadding(int input_w, int input_h, int &output_w, int &output_h) {
  auto round_mode = ((PoolingParameter *)opParameter)->round_mode_;
  auto stride_w = ((PoolingParameter *)opParameter)->stride_w_;
  auto stride_h = ((PoolingParameter *)opParameter)->stride_h_;
  auto window_w = ((PoolingParameter *)opParameter)->window_w_;
  auto window_h = ((PoolingParameter *)opParameter)->window_h_;
  auto pad_up = ((PoolingParameter *)opParameter)->pad_u_;
  auto pad_down = ((PoolingParameter *)opParameter)->pad_d_;
  auto pad_left = ((PoolingParameter *)opParameter)->pad_l_;
  auto pad_right = ((PoolingParameter *)opParameter)->pad_r_;
  std::string round_floor = "round_floor";
  std::string round_ceil = "round_ceil";
  if (round_mode == round_floor.c_str() && false) {
    output_w = floor((input_w + pad_left + pad_right - window_w) / stride_w + 1);
    output_h = floor((input_h + pad_up + pad_down - window_h) / stride_h + 1);
  } else if (round_mode == round_ceil.c_str() || true) {
    output_w = ceil((input_w + pad_left + pad_right - window_w) / stride_w + 1);
    output_h = ceil((input_h + pad_up + pad_down - window_h) / stride_h + 1);
  } else {
    MS_LOG(ERROR) << "round mode not support.";
  }

  if (pad_left > 0 || pad_up > 0) {
    if ((output_w - 1) * stride_w >= input_w + pad_left) {
      --output_w;
    }
    if ((output_h - 1) * stride_h >= input_h + pad_up) {
      --output_h;
    }
  }
  return 0;
}

int PoolingCPUKernel::OnnxPadding(int input_w, int input_h, int &output_w, int &output_h) {
  auto round_mode = ((PoolingParameter *)opParameter)->round_mode_;
  auto stride_w = ((PoolingParameter *)opParameter)->stride_w_;
  auto stride_h = ((PoolingParameter *)opParameter)->stride_h_;
  auto window_w = ((PoolingParameter *)opParameter)->window_w_;
  auto window_h = ((PoolingParameter *)opParameter)->window_h_;
  auto pad_up = ((PoolingParameter *)opParameter)->pad_u_;
  auto pad_down = ((PoolingParameter *)opParameter)->pad_d_;
  auto pad_left = ((PoolingParameter *)opParameter)->pad_l_;
  auto pad_right = ((PoolingParameter *)opParameter)->pad_r_;
  if (round_mode == "round_floor") {
    output_w = floor((input_w + pad_left + pad_right - window_w) / stride_w + 1);
    output_h = floor((input_h + pad_up + pad_down - window_h) / stride_h + 1);
  } else if (round_mode == "round_ceil") {
    MS_LOG(ERROR) << "RoundMode_CEIL mode not support.";
  } else {
    MS_LOG(ERROR) << "OnnxPadding round mode not support.";
  }
  return 0;
}

int PoolingCPUKernel::Init() { return 0; }

int PoolingCPUKernel::InferShape() {
  auto *in_tensor = inputs_.front();
  auto in_shape = in_tensor->shape();
  int input_h = in_shape.at(1);
  int input_w = in_shape.at(2);

  if (((PoolingParameter *)opParameter)->global_) {
    ((PoolingParameter *)opParameter)->window_w_ = input_w;
    ((PoolingParameter *)opParameter)->window_h_ = input_h;
  }

  auto *out_tensor = outputs_.front();
  int output_w = 0, output_h = 0;
  auto fmk_type = *((PoolingParameter *)opParameter)->fmk_type_;
  switch (fmk_type) {
      //todo
//    case lite::FmkType_TF:
//      break;
//    case lite::FmkType_CAFFE:
//      CaffePadding(input_w, input_h, output_w, output_h);
//      break;
//    case lite::FmkType_ONNX:
//      OnnxPadding(input_w, input_h, output_w, output_h);
//      break;
//    case lite::FmkType_MS:
//      break;
//    case lite::FmkType_TFLITE:
//      TfPadding(input_w, input_h, output_w, output_h);
//      break;
    default:
      MS_LOG(ERROR) << "Not support this framework.";
  }
  std::vector<int> out_shape{in_tensor->shape()};
  out_shape.at(1) = output_h;
  out_shape.at(2) = output_w;
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(in_tensor->data_type());
  return 0;
}

int PoolingCPUKernel::ReSize() { return 0; }

int PoolingCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  std::string max_pool = "max_pool";
  if (((PoolingParameter *)opParameter)->pool_mode_ == max_pool.c_str()) {
    MaxPooling(input_ptr, output_ptr, (PoolingParameter *)opParameter);
  } else {
    AvgPooling(input_ptr, output_ptr, (PoolingParameter *)opParameter);
  }
  return 0;
}

kernel::LiteKernel *CpuPoolingFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                   const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                   OpParameter *opParameter, const lite::Context *ctx,
=======
                                                   const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                   const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Pooling);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new PoolingCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Pooling, CpuPoolingFp32KernelCreator)
}  // namespace mindspore::kernel