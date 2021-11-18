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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TAG_ENV_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TAG_ENV_KERNEL_H_

#include <vector>
#include "backend/kernel_compiler/gpu/rl/environment_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/rl/tag_env_impl.cuh"

namespace mindspore {
namespace kernel {
// Class for tag environment.
// Tag is a multi-agent reinforcement learning environment.
// It is suppose that the taggers learn cooperative stategy (for example surround) to tag the runners.
// The taggers try to tag the runners. All of taggers will get same reward when they get tag the runners.
// Tag environment uses discrete action space(still, left, right, up, down), and result discrete observations
// including agent location information. All of taggers will get same reward when they get tag the runners.
// Tag environment supports multiple instances to speed sample collection. It also supports auto performance
// profiling and cuda-kernel selection.
class TagEnvironment : public Environment {
 public:
  TagEnvironment() = default;
  ~TagEnvironment();

  // Init environment. Parse environment setting, create device memory for environment setting and agent state etc.
  bool Init(const CNodePtr &cnode, void *stream_ptr) override;
  // Reset environment state include agent location and time step.
  bool Reset(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
             const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  // Execute time step.
  bool Step(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
            const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  size_t ActionSizeInBytes() override;
  size_t StateSizeInBytes() override;
  size_t RewardSizeInBytes() override;
  size_t DoneSizeInBytes() override;

 private:
  int env_num_ = 0;
  int agent_num_ = 0;
  GameSetting setting_host_;
  GameSetting *setting_device_ = nullptr;
  AgentState agent_state_host_;
  AgentState *agent_state_device_;
  float *team_reward_ = nullptr;

  enum StepKernelType { kBindBlock = 0, kCrossBlock };
  void StepKernelProfiling(const int *action, float *state, float *reward, bool *done, cudaStream_t stream);
  int enable_profiling_ = true;
  StepKernelType optimal_kernel_ = kBindBlock;
};

MS_REG_GPU_ENV(Tag, TagEnvironment)
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TAG_ENV_KERNEL_H_
