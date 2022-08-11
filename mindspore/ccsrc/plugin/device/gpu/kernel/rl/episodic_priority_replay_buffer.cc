/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/rl/episodic_priority_replay_buffer.h"

#include <curand_kernel.h>
#include <vector>
#include <tuple>
#include <memory>
#include <algorithm>
#include "kernel/kernel.h"
#include "plugin/device/gpu/hal/device/gpu_common.h"
#include "plugin/device/gpu/hal/device/gpu_memory_allocator.h"

namespace mindspore {
namespace kernel {
namespace gpu {
constexpr float kMinPriority = 1e-7;
constexpr size_t kNumSubNode = 2;

EpisodicPriorityReplayBuffer::EpisodicPriorityReplayBuffer(const int64_t &capacity, const int64_t &sequence_length,
                                                           const float &episode_alpha, const float &step_alpha,
                                                           const std::vector<std::vector<int64_t>> &shapes,
                                                           const std::vector<TypePtr> &types, const int64_t &seed0,
                                                           const int64_t &seed1) {}

EpisodicPriorityReplayBuffer::~EpisodicPriorityReplayBuffer() {}

bool EpisodicPriorityReplayBuffer::Push(const size_t &episode_id, const size_t &step_priority,
                                        const std::vector<AddressPtr> &transition, cudaStream_t stream) {}

bool EpisodicPriorityReplayBuffer::Sample(const size_t &batch_size, const float &beta, size_t *ids, float *weights,
                                          const std::vector<AddressPtr> &transition, cudaStream_t stream) {}

bool EpisodicPriorityReplayBuffer::UpdatePriorities(const size_t *step_ids, const float *priorities, const size_t &size,
                                                    cudaStream_t stream) {
  return true;
}
}  // namespace gpu
}  // namespace kernel
}  // namespace mindspore
