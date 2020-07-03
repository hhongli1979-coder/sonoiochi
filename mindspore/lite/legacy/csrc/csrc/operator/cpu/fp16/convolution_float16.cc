/*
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

#ifndef FP16_DEBUG

#include "convolution_float16.h"
#include "csrc/runtime/runtime_api.h"
#ifdef __cplusplus
extern "C" {
#endif

void ConvKernel8x8_f16_f16_aarch64_neon(size_t outputPixSize, size_t outputChnSize, size_t inputChannel,
                                        size_t kernel_size_, const float16_t **ib, const float16_t *weights,
                                        float16_t *output, size_t stride, const float16_t *bias,
                                        const size_t relu_mode_);

void ConvKernel8x8_f16_f16_k1x1_aarch64_neon(size_t outputPixSize, size_t outputChnSize, size_t inputChannel,
                                             size_t kernel_size_, const float16_t *input, const float16_t *weights,
                                             float16_t *output, size_t stride, const float16_t *bias);

#ifdef __cplusplus
} /* extern "C" */
#endif

namespace mindspore {
namespace predict_c {
ConvolutionFloat16::ConvolutionFloat16(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                       const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {
  fmk = opDef.fmkType();
  thread_count_ = ctx->threadNum;
}

ConvolutionFloat16::~ConvolutionFloat16() {
  if (fp16_bias_ptr_ != nullptr) {
    delete[] fp16_bias_ptr_;
    fp16_bias_ptr_ = nullptr;
  }

  if (fp16_weight_ptr_ != nullptr) {
    delete[] fp16_weight_ptr_;
    fp16_weight_ptr_ = nullptr;
  }

  if (fp16_input_ptr_ != nullptr) {
    delete[] fp16_input_ptr_;
    fp16_input_ptr_ = nullptr;
  }

  if (fp16_output_ptr_ != nullptr) {
    delete[] fp16_output_ptr_;
    fp16_output_ptr_ = nullptr;
  }

  if (!use_1x1_conv_) {
    if (fp16_zero_ptr_ != nullptr) {
      delete[] fp16_zero_ptr_;
      fp16_zero_ptr_ = nullptr;
    }
    if (indirect_buffer_ != nullptr) {
      delete[] indirect_buffer_;
      indirect_buffer_ = nullptr;
    }
  }
}

int ConvolutionFloat16::CreateZeroTensor(Tensor *input) {
  size_t zeroSize = 0;
  size_t zeroOffset = 0;

  if (inputChannel >= 8) {
    zeroSize = inputChannel;
    zeroOffset = 0;
  } else {
    zeroSize = inputChannel + 8;
    zeroOffset = 8;
  }

  fp16_zero_ptr_ = (float16_t *)malloc(zeroSize * sizeof(float16_t));
  if (fp16_zero_ptr_ == nullptr) {
    MS_LOGE("malloc fp16_zero_ptr_ failed, size %zu", zeroSize);
    return RET_ERROR;
  }
  (void)memset(fp16_zero_ptr_, 0, zeroSize * sizeof(float16_t));
  fp16_zero_pointer_ = fp16_zero_ptr_ + zeroOffset;

  return RET_OK;
}

int ConvolutionFloat16::InitBiasData(const Vector<Tensor *> &inputs) {
  auto bias_num = outputChannel;

  fp16_bias_ptr_ = (float16_t *)malloc(bias_num * sizeof(float16_t));
  if (fp16_bias_ptr_ == nullptr) {
    MS_LOGE("malloc fp16_bias_ptr_ failed, size %zu", bias_num);
    return RET_ERROR;
  }

  (void)memset(fp16_bias_ptr_, 0, bias_num * sizeof(float16_t));

  if (inputs.size() == 2) {
    return RET_OK;
  }

  auto src_bias_ptr = (float *)inputs[2]->GetData();

  for (int i = 0; i < bias_num; i++) {
    fp16_bias_ptr_[i] = (float16_t)src_bias_ptr[i];
  }

  return RET_OK;
}

int ConvolutionFloat16::InitParam(const Vector<Tensor *> &inputs) {
  use_1x1_conv_ = false;
  if (kernelW == 1 && kernelH == 1 && strideW == 1 && strideH == 1 && padW == 0 && padH == 0) {
    use_1x1_conv_ = true;
  }

  output_c8_ = AlignSize(outputChannel, FP16_OUTPUT_CHN_TILE_SIZE);

  kernel_size_ = kernelH * kernelW;
  output_size_ = outputHeight * outputWidth;
  output_tiled_size_ = AlignSize(output_size_, FP16_OUTPUT_PIX_TILE_SIZE);

  relu_mode_ = 0;
  if (activationType == ActivationType_RELU) {
    relu_mode_ = 1;
  }
  if (activationType == ActivationType_RELU6) {
    relu_mode_ = 2;
  }

  return RET_OK;
}

int ConvolutionFloat16::InitWeightData(const Vector<Tensor *> &inputs) {
  auto weight_size = kernel_size_ * inputChannel * output_c8_;

  fp16_weight_ptr_ = (float16_t *)malloc(weight_size * sizeof(float16_t));
  if (fp16_weight_ptr_ == nullptr) {
    MS_LOGE("malloc fp16_weight_ptr_ failed, size %zu", weight_size);
    return RET_ERROR;
  }
  (void)memset(fp16_weight_ptr_, 0, weight_size * sizeof(float16_t));

  auto src_weight_ptr = (float *)inputs[1]->GetData();
  auto dst_weight_ptr = fp16_weight_ptr_;
  for (size_t ocStart = 0; ocStart < outputChannel; ocStart += FP16_OUTPUT_CHN_TILE_SIZE) {
    const size_t blockSize = MSMIN(outputChannel - ocStart, FP16_OUTPUT_CHN_TILE_SIZE);
    for (size_t kOffset = 0; kOffset < kernel_size_; kOffset++) {
      for (size_t icOffset = 0; icOffset < inputChannel; icOffset++) {
        for (size_t ocOffset = 0; ocOffset < blockSize; ocOffset++) {
          size_t idx = (ocStart + ocOffset) * kernel_size_ * inputChannel + icOffset * kernel_size_ + kOffset;
          *dst_weight_ptr = (float16_t)src_weight_ptr[idx];
          dst_weight_ptr++;
        }

        dst_weight_ptr += FP16_OUTPUT_CHN_TILE_SIZE - blockSize;
      }
    }
  }

  return RET_OK;
}

int ConvolutionFloat16::InitDataPtr(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto input_num = inputs[0]->GetElementSize();
  fp16_input_ptr_ = (float16_t *)malloc(input_num * sizeof(float16_t));
  if (fp16_input_ptr_ == nullptr) {
    MS_LOGE("malloc fp16_input_ptr_ failed, size %zu", input_num);
    return RET_ERROR;
  }

  auto output_num = outputs[0]->GetElementSize();
  fp16_output_ptr_ = (float16_t *)malloc(output_num * sizeof(float16_t));
  if (fp16_output_ptr_ == nullptr) {
    MS_LOGE("malloc fp16_output_ptr_ failed, size %zu", output_num);
    return RET_ERROR;
  }

  if (use_1x1_conv_) {
    return RET_OK;
  }

  auto ret = CreateZeroTensor(inputs[0]);
  if (ret != RET_OK) {
    return ret;
  }

  indirect_buffer_ = (float16_t **)malloc(output_tiled_size_ * kernel_size_ * sizeof(float16_t *));
  (void)memset(indirect_buffer_,
                  0, output_tiled_size_ * kernel_size_ * sizeof(float16_t *));

  return RET_OK;
}

int ConvolutionFloat16::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 conv init : convbase init failed!");
    return ret;
  }

  ret = InitParam(inputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 conv init : param init failed!");
    return ret;
  }

  ret = InitBiasData(inputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 conv init : bias init failed!");
    return ret;
  }

  ret = InitWeightData(inputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 conv init : weight init failed!");
    return ret;
  }

  ret = InitDataPtr(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 conv init : data init failed!");
    return ret;
  }

  return RET_OK;
}

int ConvolutionFloat16::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_LOGI("float 16 resize");

  if (fp16_input_ptr_ != nullptr) {
    delete[] fp16_input_ptr_;
    fp16_input_ptr_ = nullptr;
  }

  if (fp16_output_ptr_ != nullptr) {
    delete[] fp16_output_ptr_;
    fp16_output_ptr_ = nullptr;
  }

  if (!use_1x1_conv_) {
    if (fp16_zero_ptr_ != nullptr) {
      delete[] fp16_zero_ptr_;
      fp16_zero_ptr_ = nullptr;
    }

    if (indirect_buffer_ != nullptr) {
      delete[] indirect_buffer_;
      indirect_buffer_ = nullptr;
    }
  }

  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 resize : convbase init failed!");
    return ret;
  }

  ret = InitParam(inputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 resize : param init failed!");
    return ret;
  }

  ret = InitDataPtr(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("float16 resize : data init failed!");
    return ret;
  }

  return RET_OK;
}

void ConvolutionFloat16::computeConv(const float16_t *in, float16_t *out, size_t outputPixStart, size_t outputChnStart,
                                     size_t outputPixSize, size_t outputChnSize) {
  if (use_1x1_conv_) {
    ConvKernel8x8_f16_f16_k1x1_aarch64_neon(
      outputPixSize, outputChnSize, inputChannel, kernel_size_, in + outputPixStart * inputChannel,
      fp16_weight_ptr_ + outputChnStart * inputChannel * kernel_size_,
      out + outputPixStart * outputChannel + outputChnStart, outputChannel, fp16_bias_ptr_ + outputChnStart);

    return;
  }
  auto indirectionBuf = indirect_buffer_;

  ConvKernel8x8_f16_f16_aarch64_neon(outputPixSize, outputChnSize, inputChannel, kernel_size_,
                                     const_cast<const float16_t **>(indirectionBuf + outputPixStart * kernel_size_),
                                     fp16_weight_ptr_ + outputChnStart * inputChannel * kernel_size_,
                                     out + outputPixStart * outputChannel + outputChnStart, outputChannel,
                                     fp16_bias_ptr_ + outputChnStart, relu_mode_);
  return;
}

void ConvolutionFloat16::DoPreTrans() {
  if (use_1x1_conv_) {
    return;
  }

  auto ib = indirect_buffer_;

  for (size_t out_start = 0; out_start < output_tiled_size_; out_start += FP16_OUTPUT_PIX_TILE_SIZE) {
    for (size_t out_offset = 0; out_offset < FP16_OUTPUT_PIX_TILE_SIZE; out_offset++) {
      const size_t tiled_output_index = out_start + out_offset;
      const size_t out_index = MSMIN(tiled_output_index, output_size_ - 1);

      const size_t out_h = out_index / outputWidth;
      const size_t out_w = out_index % outputWidth;

      for (size_t kh = 0; kh < kernelH; kh++) {
        const size_t in_h = out_h * strideH + kh * dilateH - padH;

        if (in_h < inputHeight) {
          for (size_t kw = 0; kw < kernelW; kw++) {
            auto in_w = out_w * strideW + kw * dilateW - padW;
            auto index = out_start * kernel_size_ + (kh * kernelW + kw) * FP16_OUTPUT_PIX_TILE_SIZE + out_offset;

            if (in_w < inputWidth) {
              ib[index] = (float16_t *)(fp16_input_ptr_ + (in_h * inputWidth + in_w) * inputChannel);
            } else {
              ib[index] = fp16_zero_pointer_;
            }
          }
        } else {
          for (size_t kw = 0; kw < kernelW; kw++) {
            auto index = out_start * kernel_size_ + (kh * kernelW + kw) * FP16_OUTPUT_PIX_TILE_SIZE + out_offset;
            ib[index] = fp16_zero_pointer_;
          }
        }
      }
    }
  }
}

void ConvolutionFloat16::Do1x1Post(const Tensor *output) {
  if (!use_1x1_conv_) {
    return;
  }

  auto outSize = output->GetElementSize();
  if (activationType == ActivationType_RELU) {
    for (size_t i = 0; i < outSize; i++) {
      if (fp16_output_ptr_[i] < 0) {
        fp16_output_ptr_[i] = 0;
      }
    }
  }

  if (activationType == ActivationType_RELU6) {
    for (size_t i = 0; i < outSize; i++) {
      if (fp16_output_ptr_[i] < 0) {
        fp16_output_ptr_[i] = 0;
        continue;
      }
      if (fp16_output_ptr_[i] > 6.0f) {
        fp16_output_ptr_[i] = 6.0f;
      }
    }
  }
}

int ConvolutionFloat16::DoExecute(int task_id) {
  for (int k = task_id * FP16_OUTPUT_PIX_TILE_SIZE; k < output_size_; k += FP16_OUTPUT_PIX_TILE_SIZE * thread_count_) {
    for (int l = 0; l < outputChannel; l += FP16_OUTPUT_CHN_TILE_SIZE) {
      computeConv(fp16_input_ptr_, fp16_output_ptr_, k, l, MSMIN(output_size_ - k, FP16_OUTPUT_PIX_TILE_SIZE),
                  MSMIN(outputChannel - l, FP16_OUTPUT_CHN_TILE_SIZE));
    }
  }

  return RET_OK;
}

int Fp16ConvRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto fp16_conv = (ConvolutionFloat16 *)cdata;
  auto ret = fp16_conv->DoExecute(task_id);
  return ret;
}

int ConvolutionFloat16::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs, Format_NCHW);
  auto src_input_data = (float *)inputs[0]->GetData();
  Nchw2Nhwc(src_input_data, fp16_input_ptr_, inputHeight, inputWidth, inputChannel, inputBatch);
  DoPreTrans();

  auto ret = LiteBackendParallelLaunch(Fp16ConvRun, this, thread_count_);
  if (ret != RET_OK) {
    return ret;
  }

  Do1x1Post(outputs[0]);
  auto dst_output_data = (float *)outputs[0]->GetData();
  Nhwc2Nchw(fp16_output_ptr_, dst_output_data, outputHeight, outputWidth, outputChannel);
  PostExecute(inputs, outputs, Format_NCHW);
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore

#endif
