/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include <random>
#include "src/runtime/kernel/arm/fp32/uniform_real_fp32.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_UniformReal;

namespace mindspore::kernel {
int UniformRealCPUKernel::Init() {
  param = reinterpret_cast<UniformRealParameter *>(parameter);
  seed_ = param->seed;
  seed2_ = param->seed2;
  return RET_OK;
}

int UniformRealCPUKernel::ReSize() { return RET_OK; }

template <typename T, typename distribution_type>
void UniformRealSample(std::default_random_engine &rng, T *buffer, size_t buffer_size, T *min_value, T *max_value) {
  distribution_type distribution(min_value, max_value);
  std::generate(buffer, buffer + buffer_size, [&]() { return distribution(); });
}

int UniformRealCPUKernel::Run() {
  auto input = reinterpret_cast<float *>(in_tensors_.at(0)->MutableData());
  MS_ASSERT(input);
  auto output0 = reinterpret_cast<float *>(out_tensors_.at(0)->MutableData());
  MS_ASSERT(output0);
  std::seed_seq sd_seq{seed_, seed2_};
  std::default_random_engine rng{sd_seq};
  UniformRealSample<float, std::uniform_real_distribution<float>>(
    rng, output0, static_cast<size_t>(out_tensors_.at(0)->ElementsNum()), 0.0f, 1.0f);
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_UniformReal, LiteKernelCreator<UniformRealCPUKernel>)
}  // namespace mindspore::kernel
