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
#include "backend/kernel_compiler/gpu/rl/tag_environment.h"

#include <memory>
#include <string>
#include <vector>
#include <tuple>
#include <map>
#include <utility>
#include "runtime/device/gpu/cuda_driver.h"

namespace mindspore {
namespace kernel {
TagEnvironment::~TagEnvironment() {
  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  allocator.FreeTensorMem(team_reward_);
  allocator.FreeTensorMem(agent_state_device_);
  allocator.FreeTensorMem(agent_state_host_.rand_state);
  allocator.FreeTensorMem(agent_state_host_.loc_x);
  allocator.FreeTensorMem(agent_state_host_.loc_y);
  allocator.FreeTensorMem(setting_device_);
}

bool TagEnvironment::Init(const CNodePtr &cnode, void *stream_ptr) {
  setting_host_.seed = AnfAlgo::GetNodeAttr<int64_t>(cnode, "seed");
  setting_host_.tagger_num = AnfAlgo::GetNodeAttr<int64_t>(cnode, "tagger_num");
  setting_host_.runner_num = AnfAlgo::GetNodeAttr<int64_t>(cnode, "runner_num");
  setting_host_.max_timestep = AnfAlgo::GetNodeAttr<int64_t>(cnode, "max_timestep");
  setting_host_.map_length = AnfAlgo::GetNodeAttr<int64_t>(cnode, "map_length");
  setting_host_.map_width = AnfAlgo::GetNodeAttr<int64_t>(cnode, "map_width");

  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  setting_device_ = static_cast<GameSetting *>(allocator.AllocTensorMem(sizeof(GameSetting)));
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(setting_device_, &setting_host_, sizeof(GameSetting), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr)),
    "cudaMemcpy failed.");

  env_num_ = AnfAlgo::GetNodeAttr<int64_t>(cnode, "environment_num");
  agent_num_ = setting_host_.tagger_num + setting_host_.runner_num;
  agent_state_host_.loc_x = static_cast<int *>(allocator.AllocTensorMem(sizeof(int) * agent_num_ * env_num_));
  agent_state_host_.loc_y = static_cast<int *>(allocator.AllocTensorMem(sizeof(int) * agent_num_ * env_num_));
  agent_state_host_.rand_state =
    static_cast<curandState *>(allocator.AllocTensorMem(sizeof(curandState) * agent_num_ * env_num_));
  agent_state_host_.time_step = 0;
  agent_state_device_ = static_cast<AgentState *>(allocator.AllocTensorMem(sizeof(AgentState)));
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(agent_state_device_, &agent_state_host_, sizeof(AgentState), cudaMemcpyHostToDevice,
                    reinterpret_cast<cudaStream_t>(stream_ptr)),
    "cudaMemcpy failed.");

  team_reward_ = static_cast<float *>(allocator.AllocTensorMem(sizeof(float) * env_num_));

  InitEnv(env_num_, agent_num_, setting_device_, agent_state_device_, reinterpret_cast<cudaStream_t>(stream_ptr));
  return true;
}

bool TagEnvironment::Reset(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                           const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto state = reinterpret_cast<float *>(outputs[0]->addr);
  ResetEnv(env_num_, agent_num_, setting_device_, agent_state_device_, state,
           reinterpret_cast<cudaStream_t>(stream_ptr));
  return true;
}

bool TagEnvironment::Step(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto action = reinterpret_cast<int *>(inputs[0]->addr);
  auto state = reinterpret_cast<float *>(outputs[0]->addr);
  auto reward = reinterpret_cast<float *>(outputs[1]->addr);
  auto done = reinterpret_cast<bool *>(outputs[2]->addr);
  StepKernelProfiling(action, state, reward, done, reinterpret_cast<cudaStream_t>(stream_ptr));
  if (optimal_kernel_ == kBindBlock) {
    StepBindBlock(env_num_, agent_num_, setting_device_, agent_state_device_, action, state, reward, done,
                  reinterpret_cast<cudaStream_t>(stream_ptr));
  } else {
    StepCrossBlock(env_num_, agent_num_, setting_device_, agent_state_device_, action, state, reward, done,
                   team_reward_, reinterpret_cast<cudaStream_t>(stream_ptr));
  }
  return true;
}

size_t TagEnvironment::ActionSizeInBytes() {
  // (env_num, agent_num, movement)
  return env_num_ * agent_num_ * sizeof(int);
}

size_t TagEnvironment::StateSizeInBytes() {
  // (env_num, agent_num, agent_num * position)
  return env_num_ * agent_num_ * agent_num_ * (sizeof(float) + sizeof(float));
}

size_t TagEnvironment::RewardSizeInBytes() {
  // (env_num, agent_num, reward)
  return env_num_ * agent_num_ * sizeof(float);
}

size_t TagEnvironment::DoneSizeInBytes() { return env_num_ * sizeof(bool); }

void TagEnvironment::StepKernelProfiling(const int *action, float *state, float *reward, bool *done,
                                         cudaStream_t stream) {
  if (!enable_profiling_) {
    return;
  }

  MS_LOG(INFO) << "Start Tag environment profiling.";

  // Alloc tmp agent state for profiling.
  auto &allocator = device::gpu::GPUMemoryAllocator::GetInstance();
  AgentState agent_state;
  agent_state.loc_x = static_cast<int *>(allocator.AllocTensorMem(sizeof(int) * agent_num_ * env_num_));
  agent_state.loc_y = static_cast<int *>(allocator.AllocTensorMem(sizeof(int) * agent_num_ * env_num_));
  agent_state.rand_state =
    static_cast<curandState *>(allocator.AllocTensorMem(sizeof(curandState) * agent_num_ * env_num_));
  AgentState *agent_tmp = static_cast<AgentState *>(allocator.AllocTensorMem(sizeof(AgentState)));
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(agent_tmp, &agent_state, sizeof(AgentState), cudaMemcpyHostToDevice, stream), "cudaMemcpy failed.");
  AgentStateCopy(env_num_, agent_num_, agent_tmp, agent_state_device_, stream);

  // Warmup
  StepBindBlock(env_num_, agent_num_, setting_device_, agent_tmp, action, state, reward, done, stream);
  StepCrossBlock(env_num_, agent_num_, setting_device_, agent_tmp, action, state, reward, done, team_reward_, stream);

  // Collect profiling info
  device::gpu::CudaDeviceStream start = nullptr;
  device::gpu::CudaDeviceStream end = nullptr;
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::CreateEvent(&start), "Failed to create event.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::CreateEvent(&end), "Failed to create event.");

  float bind_cost = 0;
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::RecordEvent(start, stream), "Failed to record event to stream.");
  StepBindBlock(env_num_, agent_num_, setting_device_, agent_tmp, action, state, reward, done, stream);
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::RecordEvent(end, stream), "Failed to record event to stream.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::SyncEvent(start), "Failed to sync event.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::SyncEvent(end), "Failed to sync event.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::ElapsedTime(&bind_cost, start, end), "Record time failed.");

  float cross_cost = 0;
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::RecordEvent(start, stream), "Failed to record event to stream.");
  StepCrossBlock(env_num_, agent_num_, setting_device_, agent_tmp, action, state, reward, done, team_reward_, stream);
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::RecordEvent(end, stream), "Failed to record event to stream.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::SyncEvent(start), "Failed to sync event.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::SyncEvent(end), "Failed to sync event.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::ElapsedTime(&cross_cost, start, end), "Record time failed.");

  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::DestroyEvent(start), "Failed to destroy event.");
  CHECK_OP_RET_WITH_EXCEPT(device::gpu::CudaDriver::DestroyEvent(end), "Failed to destroy event.");

  // Select optimal kernel
  optimal_kernel_ = bind_cost < cross_cost ? kBindBlock : kCrossBlock;

  // Free tmp agent state
  allocator.FreeTensorMem(agent_tmp);
  allocator.FreeTensorMem(agent_state.rand_state);
  allocator.FreeTensorMem(agent_state.loc_x);
  allocator.FreeTensorMem(agent_state.loc_y);

  MS_LOG(INFO) << "Tag environment profiling finish. Bind cost: " << bind_cost << ", cross cost: " << cross_cost;
  enable_profiling_ = false;
}
}  // namespace kernel
}  // namespace mindspore
