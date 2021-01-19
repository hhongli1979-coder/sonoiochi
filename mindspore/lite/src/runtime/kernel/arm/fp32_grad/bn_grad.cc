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

#include "src/runtime/kernel/arm/fp32_grad/bn_grad.h"
#include <math.h>
#include <algorithm>
#include <vector>
#include <thread>
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "nnacl/fp32_grad/batch_norm.h"
#include "include/errorcode.h"
#include "src/runtime/runtime_api.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BNGrad;

namespace mindspore::kernel {
int BNGradCPUKernel::ReSize() {
  auto *input_x = in_tensors_.at(1);
  int channels = input_x->shape().at(kNHWC_C);
  ws_size_ = 2 * thread_num_ * channels;  // dxhat and dxhathat;
  if (thread_num_ > 1) {
    ws_size_ += 2 * (thread_num_ - 1) * channels;  // dbias_tmp, dscale_tmp;
  }
  set_workspace_size(ws_size_ * sizeof(float));
  return RET_OK;
}
#if 0
void print_vector(std::string label, float *v, int size) {
  std::cout << label << ":";
  for (int i = 0; i < size; i++) std::cout << v[i] << " ";
  std::cout << "\n";
}
#endif
int BNGradCPUKernel::Init() { return ReSize(); }

int BNGradCPUKernel::Execute(int task_id) {
  auto *input_yt = in_tensors_.at(0);
  auto *input_x = in_tensors_.at(1);
  auto *input_scale = in_tensors_.at(2);
  auto *input_mean = in_tensors_.at(3);
  auto *input_var = in_tensors_.at(4);
  auto bn_param = reinterpret_cast<BNGradParameter *>(op_parameter_);
  int stage = stage_;
  int thread_num = thread_num_;
  float *save_mean = reinterpret_cast<float *>(input_mean->MutableData());
  float *save_var = reinterpret_cast<float *>(input_var->MutableData());

  auto *output_dx = out_tensors_.at(0);
  auto *output_scale = out_tensors_.at(1);
  auto *output_bias = out_tensors_.at(2);
  int32_t batch = input_x->Batch();
  int32_t channels = input_x->Channel();
  int32_t spatial = input_x->Height() * input_x->Width();

  float *workspace_temp = static_cast<float *>(workspace());
  float *dxhat_sum = workspace_temp;
  float *dxhathat_sum = dxhat_sum + thread_num_ * channels;
  float *dbias_tmp = nullptr;
  float *dscale_tmp = nullptr;
  if (thread_num > 1) {
    dbias_tmp = dxhathat_sum + thread_num_ * channels;
    dscale_tmp = dbias_tmp + (thread_num_ - 1) * channels;
  }
  float *x = reinterpret_cast<float *>(input_x->MutableData());
  float *yt = reinterpret_cast<float *>(input_yt->MutableData());
  float *scale = reinterpret_cast<float *>(input_scale->MutableData());
  float *dx = reinterpret_cast<float *>(output_dx->MutableData());
  float *dbias = reinterpret_cast<float *>(output_bias->MutableData());
  float *dscale = reinterpret_cast<float *>(output_scale->MutableData());

  int total = spatial * batch;
  int stride = UP_DIV(total, thread_num);
  int count = MSMIN(stride, total - stride * task_id);
  switch (stage) {
    case 0: {
      for (int job = task_id; job < 4; job += thread_num) {
        switch (job) {
          case 0:
            var2Invar(save_var, input_var->ElementsNum(), bn_param->epsilon_);
            std::cout << "var2Invar\n";
            break;
          case 1:
            std::fill(workspace_temp, workspace_temp + ws_size_, 0.f);
            std::cout << "workspace\n";
            break;
          case 2:
            std::fill(dbias, dbias + channels, 0.f);
            std::cout << "dbias\n";
            break;
          case 3:
            std::fill(dscale, dscale + channels, 0.f);
            std::cout << "dscale\n";
            break;
        }
        if (thread_num == 1) {
          backwardAll(x, yt, save_mean, save_var, scale, total, channels, dxhat_sum, dxhathat_sum, dbias, dscale, dx);
          //      print_vector("dbias", dbias, 5);
        }
      }  // for
      break;
    }
    case 1: {
      float *dbias_used = (task_id == 0) ? dbias : dbias_tmp + (task_id - 1) * channels;
      float *dscale_used = (task_id == 0) ? dscale : dscale_tmp + (task_id - 1) * channels;

      backwardP1(x + task_id * stride*channels, yt + task_id * stride*channels, save_mean, save_var, scale, count, channels,
                 dxhat_sum + task_id * channels, dxhathat_sum + task_id * channels, dbias_used, dscale_used);
      assert(false);
      //     print_vector("dbiast", dbias_used,5);
      break;
    }
    case 2: {
      assert(false);
      for (int job = task_id; job < 4; job += thread_num) {
        switch (job) {
          case 0:
            Accumulate(dbias, dbias_tmp, channels, thread_num);
            break;
          case 1:
            Accumulate(dscale, dscale_tmp, channels, thread_num);
            break;
          case 2:
            Accumulate(dxhat_sum, dxhat_sum + channels, channels, thread_num);
            break;
          case 3:
            Accumulate(dxhathat_sum, dxhathat_sum + channels, channels, thread_num);
            break;
        }
      }
      break;
    }
    case 3: {
      assert(false);
      backwardP2(x + task_id * stride * channels, yt + task_id * stride *channels, save_mean, save_var, scale, count, channels, dxhat_sum,
                 dxhathat_sum, dx + task_id * stride*channels);

      break;
    }
  }

  return RET_OK;
}

int BNGradRun(void *cdata, int task_id) {
  MS_ASSERT(cdata != nullptr);
  auto bn_kernel = reinterpret_cast<BNGradCPUKernel *>(cdata);
  auto error_code = bn_kernel->Execute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "BNGradRun error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int BNGradCPUKernel::Run() {
  thread_num_ = context_->thread_num_;
  stage_ = 0;
  if (thread_num_ == 1) {
    int error_code = ParallelLaunch(this->context_->thread_pool_, BNGradRun, this, thread_num_);
    if (error_code != RET_OK) {
      MS_LOG(ERROR) << "BN function error error_code[" << error_code << "]";
      return RET_ERROR;
    }
  } else {
    for (int stage = 0; stage < 4; stage++) {
      stage_ = stage;
      int error_code = ParallelLaunch(this->context_->thread_pool_, BNGradRun, this, thread_num_);
      if (error_code != RET_OK) {
        MS_LOG(ERROR) << "BN function error error_code[" << error_code << "]";
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

kernel::LiteKernel *CpuBNGradFp32KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                               const std::vector<lite::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::InnerContext *ctx, const kernel::KernelKey &desc,
                                               const mindspore::lite::PrimitiveC *primitive) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_BNGrad);
  auto *kernel = new (std::nothrow) BNGradCPUKernel(opParameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new BNGradCPUKernel fail!";
    free(opParameter);
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_BNGrad, CpuBNGradFp32KernelCreator)
}  // namespace mindspore::kernel
