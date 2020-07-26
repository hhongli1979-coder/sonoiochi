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
#include <vector>
#include "src/backend/arm/opclib/pooling.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/backend/arm/opclib/pack.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Pooling;

namespace mindspore::kernel {
int PoolingCPUKernel::Init() {
  MS_ASSERT(this->opParameter != nullptr);
  auto pooling_param = reinterpret_cast<PoolingParameter *>(this->opParameter);
  auto in_tensor = this->inputs_.front();
  auto out_tensor = this->outputs_.front();
  MS_ASSERT(in_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);
  pooling_param->input_batch_ = in_tensor->Batch();
  pooling_param->input_channel_ = in_tensor->Channel();
  pooling_param->input_h_ = in_tensor->Height();
  pooling_param->input_w_ = in_tensor->Width();
  pooling_param->output_batch_ = out_tensor->Batch();
  pooling_param->output_channel_ = out_tensor->Channel();
  pooling_param->output_h_ = out_tensor->Height();
  pooling_param->output_w_ = out_tensor->Width();
  return RET_OK;
}

int PoolingCPUKernel::ReSize() { return RET_OK; }

int PoolingCPUKernel::Run() {
  auto input_ptr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  //TODO: temp fix
  if (inputs_.at(0)->GetFormat() == schema::Format_NC4HW4) {
    size_t packed_input_size =
            inputs_[0]->Channel() * inputs_[0]->Batch() * inputs_[0]->Width() * inputs_[0]->Height();
    float* new_input_ptr = reinterpret_cast<float *>(malloc(packed_input_size * sizeof(float)));
    PackNC4HW4ToNCHWFp32(input_ptr, new_input_ptr, inputs_[0]->Batch(), inputs_[0]->Height() * inputs_[0]->Width(),
            inputs_[0]->Channel());
    input_ptr = new_input_ptr;
  }
  auto output_ptr = reinterpret_cast<float *>(outputs_.at(0)->Data());
  auto param = reinterpret_cast<PoolingParameter *>(opParameter);
  if (param->max_pooling_) {
     int* indices = NULL;
    if (outputs_.at(1) != NULL)
      indices = reinterpret_cast<int *>(outputs_.at(1)->Data());
    MaxPooling(input_ptr, output_ptr, param, indices);;
  } else {
    AvgPooling(input_ptr, output_ptr, param);
  }
  return RET_OK;
}

kernel::LiteKernel *CpuPoolingFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Pooling);
  auto *kernel = new (std::nothrow) PoolingCPUKernel(opParameter, inputs, outputs);
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Pooling, CpuPoolingFp32KernelCreator)
}  // namespace mindspore::kernel

