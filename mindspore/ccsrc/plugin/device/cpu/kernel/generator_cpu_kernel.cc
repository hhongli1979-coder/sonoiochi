/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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
#include <algorithm>
#include <limits>
#include <random>
#include <functional>
#include <cmath>
#include <unordered_map>
#include <securec.h>
#include "mindspore/core/ops/ops_func_impl/generator.h"
#include "plugin/device/cpu/kernel/generator_cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
using namespace ops::generator;
namespace {
constexpr char kGenerator[] = "Generator";
using param_type = int64_t;
using state_type = uint8_t;
const auto ParamType = kNumberTypeInt64;
const auto StateType = kNumberTypeUInt8;
const auto CmdType = kNumberTypeInt64;

using ComputeFunc = std::function<bool(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &,
                                       param_type *, param_type *)>;

void GeneratorCheck(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                    const size_t input_num, const size_t output_num, const std::string &operation) {
  if (inputs.size() != input_num) {
    MS_LOG(EXCEPTION) << "For " << kGenerator << ", expected " << input_num << " inputs for '" << operation
                      << "' operation, but got '" << inputs.size() << "'.";
  }
  if (outputs.size() != output_num) {
    MS_LOG(EXCEPTION) << "For " << kGenerator << ", expected " << output_num << " outputs for '" << operation
                      << "' operation, but got '" << outputs.size() << "'.";
  }
}

/*
  Input: cmd, step_size
  Output: seed, offset
  Update offset parameter and return the old offset value.
*/
bool StepCompute(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                 param_type *seed, param_type *offset) {
  constexpr size_t kInputNum = 2;
  constexpr size_t kOutputNum = 2;
  constexpr size_t kStepSizeIdx = 1;
  constexpr size_t kOutputSeedIdx = 0;
  constexpr size_t kOutputOffsetIdx = 1;
  GeneratorCheck(inputs, outputs, kInputNum, kOutputNum, "step");

  auto step_size = *reinterpret_cast<param_type *>(inputs[kStepSizeIdx]->device_ptr());
  auto seed_output = reinterpret_cast<param_type *>(outputs[kOutputSeedIdx]->device_ptr());
  auto offset_output = reinterpret_cast<param_type *>(outputs[kOutputOffsetIdx]->device_ptr());
  *seed_output = *seed;
  *offset_output = *offset + step_size;
  std::swap(*offset_output, *offset);
  return true;
}

/*
  Input: cmd
  Output: seed
  Generate random number as new seed. Reset offset.
*/
bool SeedCompute(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                 param_type *seed, param_type *offset) {
  constexpr size_t kInputNum = 1;
  constexpr size_t kOutputNum = 1;
  GeneratorCheck(inputs, outputs, kInputNum, kOutputNum, "seed");

  auto output = reinterpret_cast<param_type *>(outputs.front()->device_ptr());
  auto rd = static_cast<param_type>(std::random_device()());
  *seed = rd;
  *output = rd;
  *offset = 0;
  return true;
}

/*
  Input: cmd
  Output: state tensor
  Return a tensor representing the generator state.
*/
bool GetStateCompute(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                     param_type *seed, param_type *offset) {
  constexpr size_t kInputNum = 1;
  constexpr size_t kOutputNum = 1;
  GeneratorCheck(inputs, outputs, kInputNum, kOutputNum, "get_state");

  auto output = reinterpret_cast<uint8_t *>(outputs.front()->device_ptr());
  auto output_size = outputs.front()->GetShapeVector().front() * sizeof(state_type);
  auto param_size = sizeof(param_type);
  auto ret = memcpy_s(static_cast<void *>(output), output_size, reinterpret_cast<void *>(seed), param_size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For " << kGenerator << ", memcpy failed.";
  }
  ret = memcpy_s(static_cast<void *>(output + param_size), output_size - param_size, reinterpret_cast<void *>(offset),
                 param_size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For " << kGenerator << ", memcpy failed.";
  }
  return true;
}

/*
  Input: cmd, state
  Output: None
  Update seed and offset from given state.
*/
bool SetStateCompute(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                     param_type *seed, param_type *offset) {
  constexpr size_t kInputNum = 2;
  constexpr size_t kOutputNum = 2;
  constexpr size_t kStateIdx = 1;
  constexpr size_t kSeedIdx = 0;
  constexpr size_t kOffsetIdx = 1;
  GeneratorCheck(inputs, outputs, kInputNum, kOutputNum, "set_state");

  auto state = reinterpret_cast<state_type *>(inputs[kStateIdx]->device_ptr());
  auto param_size = sizeof(param_type);
  auto ret = memcpy_s(reinterpret_cast<void *>(seed), param_size, static_cast<void *>(state), param_size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For " << kGenerator << ", memcpy failed.";
  }
  ret = memcpy_s(reinterpret_cast<void *>(offset), param_size, static_cast<void *>(state + param_size), param_size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For " << kGenerator << ", memcpy failed.";
  }
  return true;
}

/*
  Input: cmd
  Output: seed
  Return current seed
*/
bool InitialSeedCompute(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                        param_type *seed, param_type *offset) {
  constexpr size_t kInputNum = 1;
  constexpr size_t kOutputNum = 1;
  GeneratorCheck(inputs, outputs, kInputNum, kOutputNum, "initial_seed");

  auto output = reinterpret_cast<param_type *>(outputs.front()->device_ptr());
  *output = *seed;
  return true;
}

/*
  Input: cmd, seed
  Output: None
  Return current seed
*/
bool ManualSeedCompute(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                       param_type *seed, param_type *offset) {
  constexpr size_t kInputNum = 2;
  constexpr size_t kOutputNum = 1;
  constexpr size_t kNewSeedIdx = 1;

  GeneratorCheck(inputs, outputs, kInputNum, kOutputNum, "manual_seed");

  auto new_seed = reinterpret_cast<param_type *>(inputs[kNewSeedIdx]);
  *seed = *new_seed;
  *offset = 0;
  return true;
}
}  // namespace

using namespace mindspore::ops::generator;
bool GeneratorCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                   const std::vector<KernelTensor *> &outputs) {
  auto cmd = *reinterpret_cast<int64_t *>(inputs.front()->device_ptr());
  const static std::unordered_map<int64_t, ComputeFunc> compute_map{{STEP, StepCompute},
                                                                    {SEED, SeedCompute},
                                                                    {GET_STATE, GetStateCompute},
                                                                    {SET_STATE, SetStateCompute},
                                                                    {INITIAL_SEED, InitialSeedCompute}};
  auto iter = compute_map.find(cmd);
  if (iter == compute_map.end()) {
    MS_LOG(ERROR) << "Unknown cmd: " << cmd;
    return false;
  }
  return (iter->second)(inputs, outputs, &seed_, &offset_);
}

std::vector<KernelAttr> GeneratorCpuKernelMod::GetOpSupport() {
  const static std::vector<KernelAttr> kernel_attrs{KernelAttr().AddSkipCheckAttr(true)};
  return kernel_attrs;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Generator, GeneratorCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
