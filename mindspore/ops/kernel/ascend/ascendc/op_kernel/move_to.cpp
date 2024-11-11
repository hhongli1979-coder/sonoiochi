/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t kBlockByteSize = 32;

class MoveTo {
 public:
  __aicore__ explicit MoveTo() {}

  __aicore__ inline void setTiling(uint32_t core_num_in, uint64_t buffer_num_in, uint64_t buffer_size_in,
                                   uint64_t big_core_num_in, uint64_t small_core_data_length_in) {
    this->core_num = core_num_in;
    this->buffer_num = buffer_num_in;
    this->buffer_size = buffer_size_in;
    this->big_core_num = big_core_num_in;
    this->small_core_data_length = small_core_data_length_in;
  }

  __aicore__ inline void Init(GM_ADDR in, GM_ADDR out) {
    core_idx = GetBlockIdx();
    this->data_length = core_idx < big_core_num ? this->small_core_data_length + 32 : this->small_core_data_length;

    const uint64_t pre_big_core_num = this->core_idx < big_core_num ? core_idx : big_core_num;
    const uint64_t offset = this->core_idx * this->small_core_data_length + pre_big_core_num * 32;

    this->loop_count = data_length / this->buffer_size;
    this->tail_size = data_length % this->buffer_size;

    this->in_addr = (__gm__ int8_t*)in + offset;
    this->out_addr = (__gm__ int8_t*)out + offset;
  }

  __aicore__ inline void Process() {
    if (core_idx >= core_num) {
      return;
    }
    __ubuf__ int64_t *ub_buffer = (__ubuf__ int64_t *)get_imm(0);
    uint32_t i = 0
    for (; i < loop_count; ++i) {
      copy_gm_to_ubuf_align_b16(ub_buffer, (__ubuf__ int64_t *)in_addr + i * this->buffer_size, 0, 1, this->buffer_size, 0, 0, 0, 0);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      wait_flat(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      copy_ubuf_to_gm_align_b16((__ubuf__ int64_t *)out_addr + i * this->buffer_size, ub_buffer, 0, 1, this->buffer_size, 0, 0, 0, 0);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      wait_flat(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    if (this->tail_size == 0) {
      return;
    }
    copy_gm_to_ubuf_align_b16(ub_buffer, (__ubuf__ int64_t *)in_addr + i * this->buffer_size, 0, 1, this->buffer_size, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flat(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b16((__ubuf__ int64_t *)out_addr + i * this->buffer_size, ub_buffer, 0, 1, this->buffer_size, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flat(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  }

private:
  // Tiling data
  uint64_t core_num{0};
  uint64_t buffer_num{0};
  uint64_t buffer_size{0};
  uint64_t big_core_num{0};
  uint64_t small_core_data_length{0};

  // Calculated in Init().
  uint32_t core_idx{0};
  uint64_t data_length{0};
  uint64_t loop_count{0};
  uint64_t tail_size{0};
  __gm__ int8_t *in_addr{nullptr};
  __gm__ int8_t *out_addr{nullptr};
};

extern "C" __global__ __aicore__ void move_to(GM_ADDR in, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  const uint64_t core_num = (*(__gm__ uint64_t *)tiling_data + 0));
  const uint64_t buffer_num = (*(__gm__ uint64_t *)tiling_data + 1));
  const uint64_t buffer_size = (*(__gm__ uint64_t *)tiling_data + 2));
  const uint64_t big_core_num = (*(__gm__ uint64_t *)tiling_data + 3));
  const uint64_t small_core_data_length = (*(__gm__ uint64_t *)tiling_data + 4));

  MoveTo op;
  op.setTiling(core_num, buffer_num, buffer_size, big_core_num, small_core_data_length);
  op.Init(in, out);
  op.Process();
}