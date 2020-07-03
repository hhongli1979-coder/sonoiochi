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

#include "softmax_fp32.h"
#include "csrc/runtime/runtime_api.h"
#include "common/op_func_comm.h"

namespace mindspore {
namespace predict_c {

SoftmaxFp32::~SoftmaxFp32() {
  if (in_size_ != 1) {
    delete[] in_max_ptr;
    delete[] in_sum_ptr;
  }
}

int SoftmaxFp32::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (in_size_ != 1) {
    delete[] in_max_ptr;
    delete[] in_sum_ptr;
  }
  Init(inputs, outputs);
  return RET_OK;
}

int SoftmaxFp32::SoftMax1(int task_id) {
  const float *srcY = src_ptr_ + task_id * axis_size_;
  float *dstY = dst_ptr_ + task_id * axis_size_;
  for (int y = task_id; y < out_size_;
       y += thread_count_, srcY += axis_size_ * thread_count_, dstY += axis_size_ * thread_count_) {
    float maxValue = srcY[0];
    {
      int c = 1;
#ifdef MS_USE_ARM
#if !(defined(__ARM_FEATURE_FMA) && defined(__aarch64__))
#define vmaxvq_f32(v)             \
  ({                              \
    float __m = v[0];             \
    for (int i = 1; i < 4; i++) { \
      if (v[i] > __m) __m = v[i]; \
    }                             \
    __m;                          \
  })
#endif
      if (c + 3 < axis_size_) {
        float32x4_t maxx4 = vld1q_f32(srcY + c);
        c += 4;
        for (; c + 3 < axis_size_; c += 4) {
          maxx4 = vmaxq_f32(maxx4, vld1q_f32(srcY + c));
        }
        float value = vmaxvq_f32(maxx4);
        if (value > maxValue) maxValue = value;
      }
#endif

      for (; c < axis_size_; ++c) {
        float value = srcY[c];
        if (value > maxValue) maxValue = value;
      }
    }

    for (int c = 0; c < axis_size_; ++c) {
      dstY[c] = -srcY[c] + maxValue;
    }

    MSExp(dstY, dstY, axis_size_);

    // sum
    float sumValue = 0;

    for (int c = 0; c < axis_size_; ++c) {
      sumValue += dstY[c];
    }

    // div
    {
      int c = 0;
#ifdef MS_USE_ARM
      float div = 1.f / sumValue;
      for (; c + 3 < axis_size_; c += 4) {
        vst1q_f32(dstY + c, vmulq_n_f32(vld1q_f32(dstY + c), div));
      }
#endif
      for (; c < axis_size_; ++c) {
        dstY[c] /= sumValue;
      }
    }
  }

  return RET_OK;
}

int SoftmaxFp32::CommSoftMax1(int task_id) {
  const float *srcY = src_ptr_ + task_id * out_step_;
  float *dstY = dst_ptr_ + task_id * out_step_;
  float *maxValueSub = in_max_ptr + task_id * in_size_;

  for (int y = task_id; y < out_size_;
       y += thread_count_, srcY += out_step_ * thread_count_, dstY += out_step_ * thread_count_) {
    memcpy(maxValueSub, srcY, sizeof(float) * in_size_);
    const float *src = srcY + in_size_;
    for (int c = 1; c < axis_size_; ++c, src += in_size_) {
      for (int x = 0; x < in_size_; ++x) {
        if (src[x] > maxValueSub[x]) maxValueSub[x] = src[x];
      }
    }
    src = srcY;
    float *dst = dstY;
    for (int c = 0; c < axis_size_; ++c, src += in_size_, dst += in_size_) {
      for (int x = 0; x < in_size_; ++x) {
        dst[x] = -src[x] + maxValueSub[x];
      }
    }
  }
  return RET_OK;
}

int SoftmaxFp32::CommSoftMax2(int task_id) {
  int start = devide_size_ * task_id;
  int realSize = devide_size_;
  if (task_id == devide_num_ - 1) {
    realSize = total_size_ - start;
  }
  if (realSize > 0) {
    MSExp(dst_ptr_ + start, dst_ptr_ + start, realSize);
  }
  return RET_OK;
}

int SoftmaxFp32::CommSoftMax3(int task_id) {
  const float *srcY = src_ptr_ + task_id * out_step_;
  float *dstY = dst_ptr_ + task_id * out_step_;
  float *sumValueSub = in_sum_ptr + task_id * in_size_;
  for (int y = task_id; y < out_size_;
       y += thread_count_, srcY += out_step_ * thread_count_, dstY += out_step_ * thread_count_) {
    memset(sumValueSub, 0, sizeof(float) * in_size_);
    float *dst = dstY;
    for (int c = 0; c < axis_size_; ++c, dst += in_size_) {
      for (int x = 0; x < in_size_; ++x) {
        sumValueSub[x] += dst[x];
      }
    }
    dst = dstY;
    for (int c = 0; c < axis_size_; ++c, dst += in_size_) {
      for (int x = 0; x < in_size_; ++x) {
        dst[x] /= sumValueSub[x];
      }
    }
  }
  return RET_OK;
}

int CommSoftMax1Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto softmax = (SoftmaxFp32 *)cdata;
  softmax->CommSoftMax1(task_id);
  return RET_OK;
}

int CommSoftMax2Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto softmax = (SoftmaxFp32 *)cdata;
  softmax->CommSoftMax2(task_id);
  return RET_OK;
}

int CommSoftMax3Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto softmax = (SoftmaxFp32 *)cdata;
  softmax->CommSoftMax3(task_id);
  return RET_OK;
}

int SoftmaxFp32::CommSoftMax() {
  LiteBackendParallelLaunch(CommSoftMax1Run, this, thread_count_);
  LiteBackendParallelLaunch(CommSoftMax2Run, this, thread_count_);
  LiteBackendParallelLaunch(CommSoftMax3Run, this, thread_count_);
  return RET_OK;
}

int SoftMax1Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto softmax_1 = (SoftmaxFp32 *)cdata;
  softmax_1->SoftMax1(task_id);
  return RET_OK;
}

int SoftmaxFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_LOGD("SoftmaxFp32::Execute");
  PreExecute(inputs, outputs, Format_NCHW);

  src_ptr_ = (float *)inputs[0]->GetData();
  dst_ptr_ = (float *)outputs[0]->GetData();
  if (in_size_ == 1) {
    LiteBackendParallelLaunch(SoftMax1Run, this, thread_count_);
  } else {
    CommSoftMax();
  }
  PostExecute(inputs, outputs, Format_NCHW);

  return RET_OK;
}

int SoftmaxFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto input = inputs[0];
  real_axis_ = axis_ < 0 ? axis_ + input->GetNDim() : axis_;

  const auto dims = input->GetDims();
  int batch = dims[0];
  batch_size_ = input->GetElementSize() / batch;

  in_size_ = out_size_ = 1;
  for (int i = 0; i < real_axis_; ++i) {
    out_size_ *= dims[i];
  }
  axis_size_ = dims[real_axis_];
  for (int i = real_axis_ + 1; i < dims.size(); ++i) {
    in_size_ *= dims[i];
  }

  if (in_size_ != 1) {
    in_max_ptr = (float *)malloc(in_size_ * thread_count_ * sizeof(float));
    memset(in_max_ptr, 0, in_size_ * thread_count_ * sizeof(float));

    in_sum_ptr = (float *)malloc(in_size_ * thread_count_ * sizeof(float));
    memset(in_sum_ptr, 0, in_size_ * thread_count_ * sizeof(float));
  }

  out_step_ = in_size_ * axis_size_;
  total_size_ = in_size_ * out_size_ * axis_size_;

  devide_size_ = total_size_ / thread_count_;
  devide_size_ = UP_DIV(devide_size_, 4) * 4;
  devide_num_ = 1;
  if (devide_size_ > 0) {
    devide_num_ = UP_DIV(total_size_, devide_size_);
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
