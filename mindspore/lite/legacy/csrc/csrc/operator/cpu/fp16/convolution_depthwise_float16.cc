/*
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

#include "convolution_depthwise_float16.h"
#include "csrc/runtime/runtime_api.h"

#ifndef FP16_DEBUG
void MSConvRunForUnitDepthWiseFp16(float16_t* dst, const float16_t* src, const float16_t* weight, const float16_t* bias,
                                   size_t fw, size_t fh, size_t weight_y_step, size_t dilateX_step, size_t dilateY_step,
                                   ActivationType activationType) {
  float16_t dstValue[4] = {0.0f};
#else
void MSConvRunForUnitDepthWiseFp16(float* dst, const float* src, const float* weight, const float* bias, size_t fw,
                                   size_t fh, size_t weight_y_step, size_t dilateX_step, size_t dilateY_step,
                                   ActivationType activationType) {
  float dstValue[4] = {0.0f};
#endif

  size_t fx, fy;
  auto src_z = src;
  auto weight_z = weight;

  /* weight */
  for (fy = 0; fy < fh; ++fy) {
    auto src_y = src_z + fy * dilateY_step;
    auto weight_y = weight_z + fy * weight_y_step;
    for (fx = 0; fx < fw; ++fx) {
      auto weight_x = weight_y + 4 * fx;
      auto src_x = src_y + fx * dilateX_step;
      for (int i = 0; i < 4; i++) {
        dstValue[i] = dstValue[i] + src_x[i] * weight_x[i];
      }
    }
  }

  /* bias and relu */
  for (int i = 0; i < 4; i++) {
    dst[i] = dstValue[i] + bias[i];
    if (activationType == ActivationType_RELU) {
      dst[i] = (dst[i] < 0.0f) ? 0.0f : dst[i];
    } else if (activationType == ActivationType_RELU6) {
      if (dst[i] > 6.0f) {
        dst[i] = 6.0f;
      } else {
        dst[i] = (dst[i] < 0.0f) ? 0.0f : dst[i];
      }
    }
  }
}

#ifndef FP16_DEBUG
void MSConvRunForLineDepthwiseFp16(float16_t* dst, const float16_t* src, const float16_t* weight, const float16_t* bias,
                                   size_t width, size_t src_w_setup, size_t fw, size_t fh, size_t dilateX_step,
                                   size_t dilateY_step, size_t height, size_t srcHStep, size_t dstHStep,
                                   ActivationType activationType) {
#else

void MSConvRunForLineDepthwiseFp16(float* dst, const float* src, const float* weight, const float* bias, size_t width,
                                   size_t src_w_setup, size_t fw, size_t fh, size_t dilateX_step, size_t dilateY_step,
                                   size_t height, size_t srcHStep, size_t dstHStep, ActivationType activationType) {
#endif
  size_t dx, fx, fy;
  for (int y = 0; y < height; ++y) {
    auto srcY = src + y * srcHStep;
    auto dstY = dst + y * dstHStep;
    for (dx = 0; dx < width; ++dx) {
      auto dst_x = dstY + dx * 4;
#ifndef FP16_DEBUG
      float16_t dstValue[4] = {0.0f};
#else
      float dstValue[4] = {0.0f};
#endif

      auto src_z = srcY + src_w_setup * dx;
      auto weight_z = weight;

      /* weight */
      for (fy = 0; fy < fh; ++fy) {
        auto src_y = src_z + fy * dilateY_step;
        auto weight_y = weight_z + fy * fw * 4;
        for (fx = 0; fx < fw; ++fx) {
          auto weight_x = weight_y + 4 * fx;
          auto src_x = src_y + fx * dilateX_step;
          for (int i = 0; i < 4; i++) {
            dstValue[i] = dstValue[i] + src_x[i] * weight_x[i];
          }
        }
      }

      /* bias relu */
      for (int i = 0; i < 4; i++) {
        dst_x[i] = dstValue[i] + bias[i];

        if (activationType == ActivationType_RELU) {
          dst_x[i] = (dst_x[i] < 0.0f) ? 0.0f : dst_x[i];
        } else if (activationType == ActivationType_RELU6) {
          if (dst_x[i] > 6.0f) {
            dst_x[i] = 6.0f;
          } else {
            dst_x[i] = (dst_x[i] < 0.0f) ? 0.0f : dst_x[i];
          }
        }
      }
    }
  }
}

namespace mindspore {
namespace predict_c {
ConvDwFp16::ConvDwFp16(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs, const OpDef& opDef,
                       const InnerContext* ctx, const OpDesc& desc)
    : OpConvDw(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ConvDw fp16 : %s start", name.c_str());
  fmk_ = opDef.fmkType();
  thread_count_ = ctx->threadNum;
}

ConvDwFp16::~ConvDwFp16() {
  if (bias_ptr_ == nullptr) {
    delete[] bias_ptr_;
    bias_ptr_ = nullptr;
  }
  if (weight_ptr_ == nullptr) {
    delete[] weight_ptr_;
    weight_ptr_ = nullptr;
  }
  if (input_ptr_ == nullptr) {
    delete[] input_ptr_;
    input_ptr_ = nullptr;
  }
  if (output_ptr_ == nullptr) {
    delete[] output_ptr_;
    output_ptr_ = nullptr;
  }
}
#ifndef FP16_DEBUG
void ConvDwFp16::ComputeBorder(float16_t* dst_ptr, const float16_t* src_ptr, const float16_t* weight_ptr,
                               const float16_t* bias_ptr, int cur_left, int cur_top, int cur_right, int cur_botton) {
#else
void ConvDwFp16::ComputeBorder(float* dst_ptr, const float* src_ptr, const float* weight_ptr, const float* bias_ptr,
                               int cur_left, int cur_top, int cur_right, int cur_botton) {
#endif
  for (auto out_h = cur_top; out_h < cur_botton; out_h++) {
    auto src_h_start = out_h * strideH - padH;
    auto out_h_ptr = dst_ptr + out_h * out_h_c4_step_;
    auto in_h_ptr = src_ptr + src_h_start * in_h_c4_step_;

    auto h_in_start = MSMAX(0, (UP_DIV(-src_h_start, dilateH)));
    auto h_in_end = MSMIN(kernelH, UP_DIV(inputHeight - src_h_start, dilateH));

    if (cur_right <= cur_left) {
      return;
    }
    for (auto out_w = cur_left; out_w < cur_right; out_w++) {
      auto src_w_start = out_w * strideW - padW;
      auto out_w_ptr = out_h_ptr + 4 * out_w;
      auto in_w_ptr = in_h_ptr + src_w_start * 4;

      auto w_in_start = MSMAX(0, (UP_DIV(-src_w_start, dilateW)));
      auto w_in_end = MSMIN(kernelW, UP_DIV(inputWidth - src_w_start, dilateW));

      MSConvRunForUnitDepthWiseFp16(
        out_w_ptr, in_w_ptr + (w_in_start * dilateW + h_in_start * dilateH * inputWidth) * 4,
        weight_ptr + 4 * (kernelW * h_in_start + w_in_start), bias_ptr, w_in_end - w_in_start, h_in_end - h_in_start,
        kernelW * 4, dialate_w_c4_step_, dialate_h_c4_step_, activationType);
    }
  }
}

int ConvDwFp16::ReSize(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  if (input_ptr_ == nullptr) {
    delete[] input_ptr_;
    input_ptr_ = nullptr;
  }
  if (output_ptr_ == nullptr) {
    delete[] output_ptr_;
    output_ptr_ = nullptr;
  }

  auto ret = ConvBase::Init(inputs, outputs);
  if (RET_OK != ret) {
    MS_LOGE("Conv Dw fp16 resize base init failed");
    return ret;
  }

  ret = InitParam(inputs, outputs);
  if (RET_OK != ret) {
    MS_LOGE("Conv Dw fp16 resize init param failed");
    return ret;
  }
  return RET_OK;
}

int ConvDwFp16::DoExecute(int task_id) {
  for (int batch_index = 0; batch_index < input->Batch(); batch_index++) {
    auto dst_b_ptr = output_ptr_ + batch_index * output->GetElementSize() / output->Batch();
    auto src_b_ptr = input_ptr_ + batch_index * input->GetElementSize() / input->Batch();

    for (int c_index = task_id; c_index < outputC4; c_index += thread_count_) {
      auto src_c_ptr = src_b_ptr + in_c_c4_step_ * c_index;
      auto dst_c_ptr = dst_b_ptr + out_c_c4_step_ * c_index;
      auto bias_c_ptr = bias_ptr_ + 4 * c_index;
      auto weight_c_ptr = weight_ptr_ + weight_c4_size_ * c_index;

      ComputeBorder(dst_c_ptr, src_c_ptr, weight_c_ptr, bias_c_ptr, 0, 0, outputWidth, top_);
      ComputeBorder(dst_c_ptr, src_c_ptr, weight_c_ptr, bias_c_ptr, 0, bottom_, outputWidth, outputHeight);
      ComputeBorder(dst_c_ptr, src_c_ptr, weight_c_ptr, bias_c_ptr, 0, top_, left_, bottom_);
      ComputeBorder(dst_c_ptr, src_c_ptr, weight_c_ptr, bias_c_ptr, right_, top_, outputWidth, bottom_);

      if (right_ > left_ && bottom_ > top_) {
        MSConvRunForLineDepthwiseFp16(
          dst_c_ptr + top_ * out_h_c4_step_ + left_ * 4,
          src_c_ptr + (top_ * strideH - padH) * in_h_c4_step_ + (left_ * strideW - padW) * 4, weight_c_ptr, bias_c_ptr,
          right_ - left_, strideW * 4, kernelW, kernelH, dialate_w_c4_step_, dialate_h_c4_step_, bottom_ - top_,
          in_h_c4_step_ * strideH, out_h_c4_step_, activationType);
      }
    }
  }

  return RET_OK;
}

int Fp16ConvDwRun(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  auto conv_dw = (ConvDwFp16*)cdata;
  auto ret = conv_dw->DoExecute(task_id);
  return ret;
}

int ConvDwFp16::Execute(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  PreExecute(inputs, outputs);

  auto src_in_ptr = (float*)inputs[0]->GetData();
  for (int i = 0; i < inputs[0]->GetNC4HW4ElementSize(false); i++) {
#ifndef FP16_DEBUG
    input_ptr_[i] = (float16_t)src_in_ptr[i];
#else
    input_ptr_[i] = (float)src_in_ptr[i];
#endif
  }

  for (size_t tid = 0; tid < thread_count_; tid++) {
    DoExecute(tid);
  }

  auto dst_out_ptr = (float*)outputs[0]->GetData();
  for (int i = 0; i < outputs[0]->GetNC4HW4ElementSize(false); i++) {
    dst_out_ptr[i] = (float)output_ptr_[i];
  }

  PostExecute(inputs, outputs);
  return RET_OK;
}

int ConvDwFp16::Init(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (RET_OK != ret) {
    MS_LOGE("Conv Dw fp16 base init failed");
    return ret;
  }

  ret = InitParam(inputs, outputs);
  if (RET_OK != ret) {
    MS_LOGE("Conv Dw fp16 init param failed");
    return ret;
  }

  ret = InitWeight(inputs);
  if (RET_OK != ret) {
    MS_LOGE("Conv Dw fp16 init weight failed");
    return ret;
  }

  ret = InitBias(inputs);
  if (RET_OK != ret) {
    MS_LOGE("Conv Dw fp16 init bias failed");
    return ret;
  }

  return RET_OK;
}

int ConvDwFp16::InitParam(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  kernel_size_ = kernelW * kernelH;
  weight_c4_size_ = kernel_size_ * 4;

  in_h_c4_step_ = inputWidth * 4;
  in_c_c4_step_ = inputWidth * inputHeight * 4;

  out_h_c4_step_ = outputWidth * 4;
  out_c_c4_step_ = outputWidth * outputHeight * 4;

  dialate_h_c4_step_ = dilateH * inputWidth * 4;
  dialate_w_c4_step_ = dilateW * 4;

  thread_count_ = MSMIN(thread_count_, outputC4);

#ifndef FP16_DEBUG
  input_ptr_ = (float16_t*)malloc(inputs[0]->GetElementSize() * sizeof(float16_t));
  output_ptr_ = (float16_t*)malloc(outputs[0]->GetElementSize() * sizeof(float16_t));
#else
  input_ptr_ = (float*)malloc(inputs[0]->GetElementSize() * sizeof(float));
  output_ptr_ = (float*)malloc(outputs[0]->GetElementSize() * sizeof(float));
#endif

  left_ = static_cast<int64_t>(ceil(padW * 1.0 / strideW));
  left_ = MSMAX(left_, 0);
  left_ = MSMIN(left_, outputWidth - 1);
  right_ = static_cast<int64_t>(floor((inputWidth + padW - kernelW * dilateW) * 1.0 / strideW) + 1);
  right_ = MSMIN(right_, outputWidth);
  right_ = MSMAX(left_, right_);
  top_ = static_cast<int64_t>(ceil(padH * 1.0 / strideH));
  top_ = MSMAX(top_, 0);
  top_ = MSMIN(top_, outputHeight - 1);
  bottom_ = static_cast<int64_t>(floor((inputHeight + padH - kernelH * dilateH) * 1.0 / strideH) + 1);
  bottom_ = MSMIN(bottom_, outputHeight);
  bottom_ = MSMAX(top_, bottom_);

  return RET_OK;
}

int ConvDwFp16::InitWeight(const Vector<Tensor*>& inputs) {
  auto kernel_c4_size = outputC4 * CAL_STEP * kernelW * kernelH;
#ifndef FP16_DEBUG
  weight_ptr_ = (float16_t*)malloc(kernel_c4_size * sizeof(float16_t));
#else
  weight_ptr_ = (float*)malloc(kernel_c4_size * sizeof(float));
#endif
  (void)memset(weight_ptr_, 0, kernel_c4_size * SIZE_OF_DATA);

  auto src_weight_ptr = (float*)inputs[1]->GetData();
  auto dst_weight_ptr = weight_ptr_;

  /* weight order C4 */
  int cur = 0;
  for (size_t step = 0; step < outputChannel; step++) {
    auto c_plane = step / CAL_STEP;
    auto offset = step % CAL_STEP;
    auto dst_plane_ptr = c_plane * kernel_size_ * CAL_STEP + dst_weight_ptr;
    for (size_t i = 0; i < kernel_size_; i++) {
#ifndef FP16_DEBUG
      dst_plane_ptr[CAL_STEP * i + offset] = (float16_t)src_weight_ptr[cur++];
#else
      dst_plane_ptr[CAL_STEP * i + offset] = (float)src_weight_ptr[cur++];
#endif
    }
  }

  return RET_OK;
}

int ConvDwFp16::InitBias(const Vector<Tensor*>& inputs) {
  auto bias_size = ROUND_UP(outputChannel, 4);
#ifndef FP16_DEBUG
  bias_ptr_ = (float16_t*)malloc(bias_size * sizeof(float16_t));
#else
  bias_ptr_ = (float*)malloc(bias_size * sizeof(float));
#endif
  (void)memset(bias_ptr_, 0, bias_size * SIZE_OF_DATA);

  if (inputs.size() == 2) {
    return RET_OK;
  }

  float* src_bias_ptr = (float*)inputs[2]->GetData();

  for (size_t i = 0; i < outputChannel; i++) {
#ifndef FP16_DEBUG
    bias_ptr_[i] = (float16_t)src_bias_ptr[i];
#else
    bias_ptr_[i] = (float)src_bias_ptr[i];
#endif
  }
  return RET_OK;
}

}  // namespace predict_c
}  // namespace mindspore
