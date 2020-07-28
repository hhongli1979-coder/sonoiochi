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

#include "src/runtime/kernel/arm/fp32/reduce.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Reduce;
using mindspore::schema::ReduceMode;
using mindspore::schema::ReduceMode_ReduceMean;

namespace mindspore::kernel {
void ReduceCPUKernel::ReduceMean() {
  auto input_data = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto input_size = inputs_.at(0)->Size();
  int input_dims[8] = {0};
  auto tmp_dims = inputs_.at(0)->shape();
  memcpy(input_dims, &tmp_dims[0], tmp_dims.size() * sizeof(int));
  int input_num_dims = tmp_dims.size();
  auto output_data = reinterpret_cast<float *>(outputs_.at(0)->Data());
  int output_dims[8] = {0};
  tmp_dims = outputs_.at(0)->shape();
  memcpy(output_dims, &tmp_dims[0], tmp_dims.size() * sizeof(int));
  int output_num_dims = tmp_dims.size();

  if (num_axes_) {
    // reduce selected axes respectively
    int input_iter[8] = {0};
    ReduceMeanByAxes(input_data, input_iter, input_dims, input_num_dims, axes_, num_axes_, output_data, output_dims,
                     output_num_dims);
  } else {
    // reduce all dimensions if axis is none
    output_data[0] = ReduceMeanAll(input_data, input_size);
  }
}

int ReduceCPUKernel::Init() { return RET_OK; }

int ReduceCPUKernel::ReSize() { return RET_OK; }

int ReduceCPUKernel::Run() {
  if (static_cast<ReduceMode>(mode_) == ReduceMode_ReduceMean) {
    ReduceMean();
  } else {
    MS_LOG(ERROR) << "Reduce mode error!";
  }
  return RET_OK;
}

kernel::LiteKernel *CpuReduceFp32KernelCreator(const std::vector<lite::tensor::Tensor *> &inputs,
                                               const std::vector<lite::tensor::Tensor *> &outputs,
                                               OpParameter *opParameter, const lite::Context *ctx,
                                               const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Reduce);
  auto *kernel = new (std::nothrow) ReduceCPUKernel(reinterpret_cast<ReduceParameter *>(opParameter), inputs, outputs);
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Reduce, CpuReduceFp32KernelCreator)
}  // namespace mindspore::kernel

