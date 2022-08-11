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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_RL_EPISODIC_PRIORITY_REPLAY_BUFFER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_RL_EPISODIC_PRIORITY_REPLAY_BUFFER_H_

#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <vector>
#include <memory>
#include "kernel/kernel.h"
#include "plugin/device/gpu/kernel/rl/priority_replay_buffer.h"

namespace mindspore {
namespace kernel {
namespace gpu {
// EpisodicPriorityReplayBuffer is episodic replay buffer with priority sampling used in reinforcement learning.
// The algorithm is variant of `Prioritized Experience Replay <https://arxiv.org/abs/1511.05952>`.
// It can store episodes experience with fix sequence length. Each episode and step has has its own priority.
class EpisodicPriorityReplayBuffer {
 public:
  // Construct a fixed-length priority replay buffer.
  EpisodicPriorityReplayBuffer(const int64_t &capacity, const int64_t &sequence_length, const float &episode_alpha,
                               const float &step_alpha, const std::vector<std::vector<int64_t>> &shapes,
                               const std::vector<TypePtr> &types, const int64_t &seed0, const int64_t &seed1);
  ~EpisodicPriorityReplayBuffer();

  bool CreateNewEpisode();

  // Push an experience transition to the buffer which will be given the highest priority.
  bool Push(const size_t &episode_id, const size_t &step_priority, const std::vector<AddressPtr> &transition,
            cudaStream_t stream);

  // Sample a batch transitions with indices and bias correction weights.
  bool Sample(const size_t &batch_size, const float &beta, size_t *ids, float *weights,
              const std::vector<AddressPtr> &transition, cudaStream_t stream);

  // Update experience transitions priorities.
  bool UpdatePriorities(const size_t *step_ids, const float *priorities, const size_t &size, cudaStream_t stream);

 private:
  uint64_t seed_{42};
  curandState *rand_state_{nullptr};

  size_t capacity_{0};
  size_t sequence_length_{0};
  size_t valid_size_{0};
  size_t head_{-1UL};

  size_t capacity_pow_two_{0};
  float *max_priority_{nullptr};
  SumTree *sum_tree_{nullptr};
  std::vector<uint8_t *> fifo_replay_buffer_;

  SumTree *sum_tree_{nullptr};
  std::vector<std::shared_ptr<PriorityReplayBuffer>> steps_;
};
}  // namespace gpu
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_RL_EPISODIC_PRIORITY_REPLAY_BUFFER_H_
