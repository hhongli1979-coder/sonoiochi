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
#include "backend/kernel_compiler/cpu/random_cpu_kernel.h"

#include <thread>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {

void RandomCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 1) {
    MS_LOG(ERROR) << "Input number is " << input_num << ", but random op needs 1 input.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(ERROR) << "Output number is " << output_num << ", but random op needs 1 output.";
  }
  auto output_shape = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  for (size_t i = 0; i < output_shape.size(); i++) {
    output_size_ *= output_shape[i];
  }
  seed_ = GetValue<int>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("seed"));
  seed2_ = GetValue<int>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("seed2"));
}

bool RandomCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspace*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  auto output_addr = reinterpret_cast<float *>(outputs[0]->addr);
  if (output_size_ == 0) {
    MS_LOG(ERROR) << "output data shape is error";
  }
  size_t thread_num = 16;
  if (output_size_ <= thread_num) {
    thread_num = 1;
  }
  size_t batchSize = output_size_ / thread_num;
  std::vector<std::thread> threads(thread_num);
  mindspore::kernel::PhiloxGenerator generator = mindspore::kernel::PhiloxGenerator(seed_, seed2_);
  if (thread_num != 1) {
    for (size_t i = 0; i < thread_num - 1; i++) {
      float *offset_ptr = output_addr + batchSize * i;
      threads[i] = std::thread(mindspore::kernel::FillRandoms<
                                 mindspore::kernel::NormalDistribution<mindspore::kernel::PhiloxGenerator, float>>,
                               generator, offset_ptr, batchSize, i);
    }
    float *offset_ptr = output_addr + batchSize * (thread_num - 1);
    threads[thread_num - 1] = std::thread(
      mindspore::kernel::FillRandoms<mindspore::kernel::NormalDistribution<mindspore::kernel::PhiloxGenerator, float>>,
      generator, offset_ptr, output_size_ - (thread_num - 1) * batchSize, thread_num - 1);
  } else {
    threads[0] = std::thread(
      mindspore::kernel::FillRandoms<mindspore::kernel::NormalDistribution<mindspore::kernel::PhiloxGenerator, float>>,
      generator, output_addr, output_size_, 0);
  }
  for (size_t i = 0; i < thread_num; i++) {
    threads[i].join();
  }
  return true;
}

}  // namespace kernel
}  // namespace mindspore
