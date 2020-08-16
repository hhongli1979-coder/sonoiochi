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
#ifndef MINDSPORE_CCSRC_KERNEL_CPU_RANDOM_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_RANDOM_CPU_KERNEL_H_

#include "backend/kernel_compiler/cpu/philox_generator.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <class T, typename vartype>
class NormalDistribution;
template <class T>
class NormalDistribution<T, float> {
 public:
  std::array<float, gResultNum> result;

  bool UInt32ToFloat32(uint32_t input, float *output) {
    const uint32_t temp_value = input & 0x7fffffu;
    const uint32_t exp = static_cast<uint32_t>(127);
    const uint32_t val = (exp << 23) | temp_value;
    errno_t mem_ret;
    mem_ret = memcpy_s(output, sizeof(val), &val, sizeof(val));
    if (mem_ret != EOK) {
      std::cout << "UInt32ToFloat32 memcpy is failed" << std::endl;
      return false;
    }
    *output = *output - 1.0f;
    return true;
  }

  std::array<float, gResultNum> operator()(T *generator) {
    std::array<uint32_t, 4> generate_value = (*generator)();
    const float PI = 3.14;
    for (uint32_t i = 0; i < gResultNum; i += 2) {
      float temp[2];
      UInt32ToFloat32(generate_value[i], &temp[0]);
      UInt32ToFloat32(generate_value[i + 1], &temp[1]);
      const float threshold = 1.0e-7f;
      temp[0] = temp[0] < threshold ? threshold : temp[0];
      temp[1] = temp[1] < threshold ? threshold : temp[1];
      result[i] = sqrt(-2.0 * log(temp[0])) * sin(2 * PI * temp[1]);
      result[i + 1] = sqrt(-2.0 * log(temp[0])) * cos(2 * PI * temp[1]);
    }
    return result;
  }
};

template <class T>
bool FillRandoms(PhiloxGenerator generator, float *output, int64_t vet_size, int64_t thread_Id) {
  T distribution;
  errno_t mem_ret;
  generator.JumpStep((vet_size * thread_Id + gResultNum - 1) / gResultNum);
  for (int32_t i = 0; i < vet_size; i += gResultNum) {
    auto outputResult = distribution(&generator);
    if (vet_size - i >= gResultNum) {
      mem_ret = memcpy_s(&output[i], gResultNum * sizeof(float), &outputResult[0], gResultNum * sizeof(float));
    } else {
      mem_ret = memcpy_s(&output[i], (vet_size - i) * sizeof(float), &outputResult[0], (vet_size - i) * sizeof(float));
    }
    if (mem_ret != EOK) {
      std::cout << "FillRandoms memcpy is failed" << std::endl;
      return false;
    }
  }
  return true;
}

//enum RandomOptype { RANDOM_OP_NORMAL = 0};
//const std::map<std::string, RandomOptype> kRandomOpTypeMap = {"StandardNormal", RANDOM_OP_NORMAL};
class RandomCPUKernel : public CPUKernel {
 public:
  RandomCPUKernel() = default;    
  ~RandomCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;
  
  protected:
    void InitSizeLists();

 private:
  //RandomOptype random_op_type_;
  size_t input_size_0_;
  size_t input_size_1_;
  size_t input_size_2_;
  size_t output_size_;
  size_t workspace_size_;
  int seed_;
  int seed2_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};

MS_REG_CPU_KERNEL(StandardNormal, KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
                RandomCPUKernel);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_RANDOM_CPU_KERNEL_H_
