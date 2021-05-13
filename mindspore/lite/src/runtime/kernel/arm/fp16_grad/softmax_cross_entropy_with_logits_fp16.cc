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

#include <math.h>
#include "src/kernel_registry.h"
#include "nnacl/softmax_parameter.h"
#include "nnacl/fp16/softmax_fp16.h"
#include "src/runtime/kernel/arm/fp16_grad/softmax_cross_entropy_with_logits_fp16.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SoftmaxCrossEntropyWithLogits;

namespace mindspore::kernel {

int SoftmaxCrossEntropyWithLogitsCPUKernelFp16::Init() { return ReSize(); }

void SoftmaxCrossEntropyWithLogitsCPUKernelFp16::ForwardPostExecuteFp16(const float16_t *labels, const float16_t *logits, float16_t *grads,
                                                                float16_t *output2) const {
  float16_t eps = 1e-6;
  if (grads != nullptr) {
    for (int i = 0; i < param_->batch_size_; ++i) {
      float16_t loss = 0.f;
      for (size_t j = 0; j < param_->number_of_classes_; ++j) {
        float16_t logit =
          -logf(logits[i * param_->number_of_classes_ + j] <= 0.0 ? eps : logits[i * param_->number_of_classes_ + j]);
        grads[i * param_->number_of_classes_ + j] =
          (logits[i * param_->number_of_classes_ + j] - labels[i * param_->number_of_classes_ + j]);
        loss += labels[i * param_->number_of_classes_ + j] * logit;
      }
      output2[i] = loss;
    }
  } else {
    for (int i = 0; i < param_->batch_size_; ++i) {
      float16_t loss = 0.f;
      for (size_t j = 0; j < param_->number_of_classes_; ++j) {
        float16_t logit =
          -logf(logits[i * param_->number_of_classes_ + j] <= 0.0 ? eps : logits[i * param_->number_of_classes_ + j]);
        loss += labels[i * param_->number_of_classes_ + j] * logit;
      }
      output2[i] = loss;
    }
  }
}

int SoftmaxCrossEntropyWithLogitsCPUKernelFp16::Execute(int task_id) {
  auto ins = reinterpret_cast<float16_t *>(in_tensors_.at(0)->data_c());
  auto labels = reinterpret_cast<float16_t *>(in_tensors_.at(1)->data_c());
  float16_t *out = reinterpret_cast<float16_t *>(out_tensors_.at(0)->data_c());
  float16_t *grads = nullptr;
  if (IsTrain() && out_tensors_.size() > 1) {
    grads = reinterpret_cast<float16_t *>(out_tensors_.at(1)->data_c());
  }
  size_t data_size = in_tensors_.at(0)->ElementsNum();

  MS_ASSERT(out != nullptr);
  MS_ASSERT(labels != nullptr);
  MS_ASSERT(ins != nullptr);
  float16_t *losses_ = static_cast<float16_t *>(workspace());
  float16_t *sum_data_ = losses_ + data_size;
  std::fill(losses_, losses_ + data_size, 0);
  std::fill(sum_data_, sum_data_ + sm_params_.input_shape_[0], 0);
  SoftmaxFp16(ins, losses_, sum_data_, &sm_params_);
  ForwardPostExecuteFp16(labels, losses_, grads, out);
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsFp16Run(void *cdata, int task_id) {
  auto softmax_kernel = reinterpret_cast<SoftmaxCrossEntropyWithLogitsCPUKernelFp16 *>(cdata);
  auto error_code = softmax_kernel->Execute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropy error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsCPUKernelFp16::Run() {
  int error_code = ParallelLaunch(static_cast<const lite::InnerContext *>(this->context_)->thread_pool_, SoftmaxCrossEntropyWithLogitsFp16Run, this, 1);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropy function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SoftmaxCrossEntropyWithLogitsCPUKernelFp16::ReSize() {
  auto dims = in_tensors_.at(0)->shape();
  param_->n_dim_ = 2;
  param_->number_of_classes_ = dims.at(1);
  param_->batch_size_ = dims.at(0);
  for (unsigned int i = 0; i < dims.size(); i++) param_->input_shape_[i] = dims.at(i);
  if (this->in_tensors_.size() != 2) {
    MS_LOG(ERROR) << "softmax entropy loss should have two inputs";
    return RET_ERROR;
  }
  auto *in0 = in_tensors_.front();
  if (in0 == nullptr) {
    MS_LOG(ERROR) << "softmax etropy loss in0 have no data";
    return RET_ERROR;
  }

  size_t data_size = in_tensors_.at(0)->ElementsNum();
  set_workspace_size((data_size + dims.at(0)) * sizeof(float16_t));
  sm_params_.n_dim_ = 2;
  sm_params_.element_size_ = data_size;
  sm_params_.axis_ = 1;
  for (size_t i = 0; i < dims.size(); i++) sm_params_.input_shape_[i] = dims.at(i);

  return RET_OK;
}


REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_SoftmaxCrossEntropyWithLogits,
           LiteKernelCreator<SoftmaxCrossEntropyWithLogitsCPUKernelFp16>)
}  // namespace mindspore::kernel
