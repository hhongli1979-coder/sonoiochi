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

#include "backend/kernel_compiler/gpu/cuda_impl/rl/tag_env_impl.cuh"
#include <assert.h>
#include <algorithm>

__global__ void InitKernel(const int env_num, const int agent_num, const GameSetting *setting,
                           AgentState *agent_state) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < env_num * agent_num; i += gridDim.x * blockDim.x) {
    curand_init(setting->seed, i, 0, &agent_state->rand_state[i]);
  }
}

void InitEnv(const int env_num, const int agent_num, const GameSetting *setting, AgentState *state,
             cudaStream_t stream) {
  InitKernel<<<(env_num * agent_num + 255) / 256, 256, 0, stream>>>(env_num, agent_num, setting, state);
}

__global__ void ResetKernel(const int env_num, const int agent_num, const GameSetting *setting, AgentState *agent_state,
                            float *state) {
  // Reset the agent state
  for (size_t gaid = blockIdx.x * blockDim.x + threadIdx.x; gaid < env_num * agent_num;
       gaid += gridDim.x * blockDim.x) {
    auto local_state = agent_state->rand_state[gaid];
    // curand_uniform result [0, 1), cache x y to registers.
    int x = static_cast<int>(curand_uniform(&local_state) * setting->map_width);
    int y = static_cast<int>(curand_uniform(&local_state) * setting->map_length);
    agent_state->rand_state[gaid] = local_state;
    agent_state->loc_x[gaid] = x;
    agent_state->loc_y[gaid] = y;
    agent_state->time_step = 0;

    const int eid = gaid / agent_num;
    const int aid = gaid % agent_num;
    const int state_size_per_agent = agent_num * 2;
    const size_t base = eid * agent_num * state_size_per_agent + aid * 2;
    for (int id = 0; id < agent_num; id++) {
      size_t offset = base + id * state_size_per_agent;
      state[offset] = x;
      state[offset + 1] = y;
    }
  }
}

void ResetEnv(const int env_num, const int agent_num, const GameSetting *setting, AgentState *agent_state, float *state,
              cudaStream_t stream) {
  ResetKernel<<<(env_num * agent_num + 255) / 256, 256, 0, stream>>>(env_num, agent_num, setting, agent_state, state);
}

__global__ void StepBindBlockKernel(const int env_num, const int agent_num, const GameSetting *setting,
                                    AgentState *agent_state, const int *action, float *state, float *reward,
                                    bool *done) {
  __shared__ int tagged_num;
  extern __shared__ int agent_loc[];
  int *loc_x = agent_loc;
  int *loc_y = agent_loc + agent_num;

  int eid = blockIdx.x;
  for (int i = threadIdx.x; i < agent_num; i += blockDim.x) {
    int gaid = eid * agent_num + i;

    // Parse discrete action.
    int action_offset = action[gaid] * 2;
    assert(action_offset <= 8);
    int action_x = setting->index_to_action[action_offset];
    int action_y = setting->index_to_action[action_offset + 1];

    // Update agent location.
    int x = agent_state->loc_x[gaid] + action_x;
    int y = agent_state->loc_y[gaid] + action_y;
    x = min(max(0, x), setting->map_width - 1);
    y = min(max(0, y), setting->map_length - 1);
    loc_x[i] = x;
    loc_y[i] = y;
    agent_state->loc_x[gaid] = x;
    agent_state->loc_y[gaid] = y;
    __syncthreads();

    // Calculate team reward.
    bool is_runner = i > setting->tagger_num;
    if (is_runner) {
      for (int tid = 0; tid < setting->tagger_num; tid++) {
        // Every runner only tagged by one tagger;
        if (x == loc_x[tid] && y == loc_y[tid]) {
          atomicAdd(&tagged_num, 1);
          break;
        }
      }
    }
    __syncthreads();

    // Construct observation.
    const int state_size_per_agent = agent_num * 2;
    const size_t base = eid * agent_num * state_size_per_agent + i * 2;
    for (int id = 0; id < agent_num; id++) {
      size_t offset = base + id * state_size_per_agent;
      state[offset] = x;
      state[offset + 1] = y;
    }

    reward[gaid] = is_runner ? -tagged_num : tagged_num;

    if (i == 0) {
      agent_state->time_step++;
      done[eid] = agent_state->time_step >= setting->max_timestep;
    }
  }
}

void StepBindBlock(const int env_num, const int agent_num, const GameSetting *setting, AgentState *agent_state,
                   const int *action, float *state, float *reward, bool *done, cudaStream_t stream) {
  size_t shm_size = env_num * agent_num * sizeof(float) * 2;
  StepBindBlockKernel<<<env_num, 256, shm_size, stream>>>(env_num, agent_num, setting, agent_state, action, state,
                                                          reward, done);
}

__global__ void UpdateAgentLoc(const int env_num, const int agent_num, const GameSetting *setting,
                               AgentState *agent_state, const int *action, float *state, bool *done) {
  int total_agent = env_num * agent_num;
  for (size_t gaid = blockIdx.x * blockDim.x + threadIdx.x; gaid < total_agent; gaid += gridDim.x * blockDim.x) {
    int action_offset = action[gaid] * 2;
    assert(action_offset <= 8);
    int x = setting->index_to_action[action_offset];
    int y = setting->index_to_action[action_offset + 1];

    x += agent_state->loc_x[gaid];
    y += agent_state->loc_y[gaid];
    x = min(max(0, x), setting->map_width - 1);
    y = min(max(0, y), setting->map_length - 1);
    agent_state->loc_x[gaid] = x;
    agent_state->loc_y[gaid] = y;

    // Construct observation.
    const int eid = gaid / agent_num;
    const int aid = gaid % agent_num;
    const int state_size_per_agent = agent_num * 2;
    const size_t base = eid * agent_num * state_size_per_agent + aid * 2;
    for (int id = 0; id < agent_num; id++) {
      size_t offset = base + id * state_size_per_agent;
      state[offset] = x;
      state[offset + 1] = y;
    }

    if (aid == 0) {
      agent_state->time_step++;
      done[eid] = agent_state->time_step >= setting->max_timestep;
    }
  }
}

__global__ void CalcTeamReward(const int env_num, const int agent_num, const GameSetting *setting,
                               AgentState *agent_state, float *team_reward) {
  const int runner_num_per_env = setting->runner_num;
  const int total_runner_num = env_num * runner_num_per_env;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total_runner_num; i += gridDim.x * blockDim.x) {
    const int eid = i / runner_num_per_env;
    const int rid = eid * agent_num + i % runner_num_per_env + setting->tagger_num;

    int x = agent_state->loc_x[rid];
    int y = agent_state->loc_y[rid];
    for (int j = 0; j < setting->tagger_num; j++) {
      int tid = eid * agent_num + j;
      if (x == agent_state->loc_x[tid] && y == agent_state->loc_y[tid]) {
        atomicAdd(&team_reward[eid], i);
      }
    }
  }
}

__global__ void CalcAgentReward(const int env_num, const int agent_num, const GameSetting *setting,
                                AgentState *agent_state, float *state, float *reward, bool *done, float *team_reward) {
  int total_agent_num = env_num * agent_num;
  for (size_t gaid = blockIdx.x * blockDim.x + threadIdx.x; gaid < total_agent_num; gaid += gridDim.x * blockDim.x) {
    int eid = gaid / agent_num;
    int aid = gaid % agent_num;
    reward[gaid] = aid >= setting->tagger_num ? -team_reward[eid] : team_reward[eid];
  }
}

void StepCrossBlock(const int env_num, const int agent_num, const GameSetting *setting, AgentState *agent_state,
                    const int *action, float *state, float *reward, bool *done, float *team_reward,
                    cudaStream_t stream) {
  // Update agent location, construct observation, done.
  int block_dim = 256;
  int grid_dim = (env_num * agent_num + block_dim - 1) / block_dim;
  UpdateAgentLoc<<<grid_dim, block_dim, 0, stream>>>(env_num, agent_num, setting, agent_state, action, state, done);

  // Calculate team reward.
  cudaMemsetAsync(team_reward, 0, sizeof(float) * env_num, stream);
  CalcTeamReward<<<grid_dim, block_dim, 0, stream>>>(env_num, agent_num, setting, agent_state, team_reward);

  // Calculate agent reward.
  CalcAgentReward<<<grid_dim, block_dim, 0, stream>>>(env_num, agent_num, setting, agent_state, state, reward, done,
                                                      team_reward);
}

__global__ void AgentStateCopyKernel(const int env_num, const int agent_num, AgentState *dst, AgentState *src) {
  int total_agent_num = env_num * agent_num;
  for (size_t gaid = blockIdx.x * blockDim.x + threadIdx.x; gaid < total_agent_num; gaid += gridDim.x * blockDim.x) {
    dst->loc_x[gaid] = src->loc_x[gaid];
    dst->loc_y[gaid] = src->loc_y[gaid];
    dst->rand_state[gaid] = src->rand_state[gaid];

    if (gaid == 0) {
      dst->time_step = src->time_step;
    }
  }
}

void AgentStateCopy(const int env_num, const int agent_num, AgentState *dst, AgentState *src, cudaStream_t stream) {
  int block_dim = 256;
  int grid_dim = (env_num * agent_num + block_dim - 1) / block_dim;
  AgentStateCopyKernel<<<grid_dim, block_dim, 0, stream>>>(env_num, agent_num, dst, src);
}
