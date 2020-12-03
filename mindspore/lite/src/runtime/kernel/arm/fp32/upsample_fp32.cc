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

#include "src/runtime/kernel/arm/fp32/upsample_fp32.h"
#include <algorithm>
#include "nnacl/fp32/resize_fp32.h"
#include "nnacl/pack.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::Format_NCHW;
using mindspore::schema::Format_NHWC;
using mindspore::schema::PrimitiveType_Upsample;

namespace mindspore::kernel {
int UpsampleCPUKernel::Init() {
  param_ = reinterpret_cast<UpsampleParameter *>(op_parameter_);
  MS_ASSERT(param_ != nullptr);
  auto input_tensor = in_tensors_.at(0);
  MS_ASSERT(input_tensor != nullptr);
  if (input_tensor->format() != Format_NHWC && input_tensor->format() != Format_NCHW) {
    MS_LOG(ERROR) << "Upsample support tensor format NHWC and HCHW";
    return RET_ERROR;
  }

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int UpsampleCPUKernel::ReSize() {
  auto ret = RET_OK;
  auto out_tensor = out_tensors_.at(0);
  MS_ASSERT(out_tensor);
  auto out_shape = out_tensor->shape();
  if (out_shape.size() != 4) {
    MS_LOG(ERROR) << "Upsample out tensor dim should be 4";
    return RET_ERROR;
  }
  new_height_ = out_tensor->Height();
  new_width_ = out_tensor->Width();

  auto input = in_tensors_.at(0);
  MS_ASSERT(input);
  input_nhwc_shape_.clear();
  input_nhwc_shape_.push_back(input->Batch());
  input_nhwc_shape_.push_back(input->Height());
  input_nhwc_shape_.push_back(input->Width());
  input_nhwc_shape_.push_back(input->Channel());
  output_nhwc_shape_.clear();
  output_nhwc_shape_.push_back(out_tensor->Batch());
  output_nhwc_shape_.push_back(out_tensor->Height());
  output_nhwc_shape_.push_back(out_tensor->Width());
  output_nhwc_shape_.push_back(out_tensor->Channel());

  if (param_->method_ == 0) {  // bilinear
    FreeTmpBuffer();
    ret = MallocTmpBuffer();
    if (ret != RET_OK) {
      FreeTmpBuffer();
      return ret;
    }
    ret = PrepareResizeBilinear(input_nhwc_shape_.data(), output_nhwc_shape_.data(), align_corners_, y_bottoms_,
                                y_tops_, x_lefts_, x_rights_, y_bottom_weights_, x_left_weights_);
    if (ret != RET_OK) {
      FreeTmpBuffer();
    }
  }
  return ret;
}

int UpsampleImpl(void *cdata, int task_id) {
  auto upsample_kernel = reinterpret_cast<UpsampleCPUKernel *>(cdata);
  auto error_code = upsample_kernel->RunImpl(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Upsample Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int UpsampleCPUKernel::RunImpl(int task_id) {
  MS_ASSERT(in_tensors_.size() == 2);
  auto input = in_tensors_.at(0);  // input to be upsampled(resized)

  int ret = 0;
  switch (param_->method_) {
    case static_cast<int>(schema::ResizeMethod_LINEAR): {
      // support only bilinear, that is h and w.
      int n_h_begin, n_h_end;
      int n = input->Batch();
      int h = new_height_;
      int unit = UP_DIV(n * h, context_->thread_num_);
      n_h_begin = unit * task_id;
      n_h_end = std::min(n_h_begin + unit, n * h);
      int c = input->Channel();
      float *line0 = line_buffer_ + new_width_ * c * 2 * task_id;
      float *line1 = line0 + new_width_ * c;
      ret = ResizeBilinear2(input_nhwc_data_, output_nhwc_data_, input_nhwc_shape_.data(), output_nhwc_shape_.data(),
                            y_bottoms_, y_tops_, x_lefts_, x_rights_, y_bottom_weights_, x_left_weights_, line0, line1,
                            n_h_begin, n_h_end);

      break;
    }
    case static_cast<int>(schema::ResizeMethod_NEAREST): {
      align_corners_ = false;
      ret = ResizeNearestNeighbor(input_nhwc_data_, output_nhwc_data_, input_nhwc_shape_.data(),
                                  output_nhwc_shape_.data(), align_corners_, task_id, context_->thread_num_);
      break;
    }
    default: {
      MS_LOG(ERROR) << "Upsample unknown method " << param_->method_;
      ret = RET_ERROR;
    }
  }
  return ret;
}

int UpsampleCPUKernel::MallocNHWCData() {
  auto input = in_tensors_.at(0);
  MS_ASSERT(input != nullptr);
  MS_ASSERT(context_ != nullptr);
  MS_ASSERT(context_->allocator != nullptr);
  if (input->format() == Format_NHWC) {
    input_nhwc_data_ = reinterpret_cast<float *>(input->data_c());
    MS_ASSERT(input_nhwc_data_ != nullptr);
  } else {  // nchw
    input_nhwc_data_ = reinterpret_cast<float *>(context_->allocator->Malloc(input->Size()));
    if (input_nhwc_data_ == nullptr) {
      MS_LOG(ERROR) << "input_nhwc_data_ malloc failed";
      return RET_ERROR;
    }
    MS_ASSERT(input->data_c() != nullptr);
    PackNCHWToNHWCFp32(input->data_c(), input_nhwc_data_, input->Batch(), input->Height() * input->Width(),
                       input->Channel());
  }

  auto output = out_tensors().front();
  MS_ASSERT(output != nullptr);
  if (output->format() == Format_NHWC) {
    output_nhwc_data_ = reinterpret_cast<float *>(output->data_c());
    MS_ASSERT(output_nhwc_data_ != nullptr);
  } else {
    output_nhwc_data_ = reinterpret_cast<float *>(context_->allocator->Malloc(output->Size()));
    if (output_nhwc_data_ == nullptr) {
      MS_LOG(ERROR) << "output_nhwc_data_ malloc failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

void UpsampleCPUKernel::FreeNHWCData() {
  auto input = in_tensors_.at(0);
  MS_ASSERT(input != nullptr);
  MS_ASSERT(context_ != nullptr);
  MS_ASSERT(context_->allocator != nullptr);
  if (input->format() == Format_NCHW) {
    context_->allocator->Free(input_nhwc_data_);
    input_nhwc_data_ = nullptr;
    context_->allocator->Free(output_nhwc_data_);
    output_nhwc_data_ = nullptr;
  }
}

int UpsampleCPUKernel::Run() {
  auto ret = MallocNHWCData();
  if (ret != RET_OK) {
    FreeTmpBuffer();
    FreeNHWCData();
  }
  int error_code = ParallelLaunch(this->context_->thread_pool_, UpsampleImpl, this, context_->thread_num_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "Upsample run error, error_code[" << error_code << "]";
    FreeTmpBuffer();
    FreeNHWCData();
    return RET_ERROR;
  }

  auto out_tensor = out_tensors_.at(0);
  MS_ASSERT(out_tensor != nullptr);
  if (out_tensor->format() == Format_NCHW) {
    auto out_data = out_tensor->data_c();
    MS_ASSERT(out_data != nullptr);
    PackNHWCToNCHWFp32(output_nhwc_data_, out_data, out_tensor->Batch(), out_tensor->Height() * out_tensor->Width(),
                       out_tensor->Channel());
  }
  FreeNHWCData();
  return RET_OK;
}

kernel::LiteKernel *CpuUpsampleFp32KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                                 const std::vector<lite::Tensor *> &outputs, OpParameter *parameter,
                                                 const lite::InnerContext *ctx, const KernelKey &desc,
                                                 const mindspore::lite::PrimitiveC *primitive) {
  MS_ASSERT(parameter != nullptr);
  MS_ASSERT(desc.type == PrimitiveType_Upsample);
  auto *kernel = new (std::nothrow) UpsampleCPUKernel(parameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Create kernel failed, name: " << parameter->name_;
    free(parameter);
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << parameter->name_
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(parameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Upsample, CpuUpsampleFp32KernelCreator)
}  // namespace mindspore::kernel
