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

  __aicore__ inline void setTiling(uint32_t core_num_in, uint64_t buffer_num_in, uint64_t buffer_size_in, uint64_t big_core_num_in,
                                   uint64_t big_core_loop_count, uint64_t big_core_copy_len,
                                   uint64_t big_core_copy_count, uint64_t big_core_tail_copy_size,
                                   uint64_t big_core_tail_copy_len, uint64_t big_core_tail_copy_count,
                                   uint64_t small_core_loop_count, uint64_t small_core_copy_len,
                                   uint64_t small_core_copy_count, uint64_t small_core_tail_copy_size,
                                   uint64_t small_core_tail_copy_len, uint64_t small_core_tail_copy_count,
                                   uint64_t small_core_block_num_in) {
    core_idx = GetBlockIdx();
    this->core_num = core_num_in;
    this->buffer_num = buffer_num_in;
    this->buffer_size = buffer_size_in;
    this->big_core_num = big_core_num_in;
    if (core_idx < big_core_num) {
      this->loop_count = big_core_loop_count;
      this->copy_len = big_core_copy_len;
      this->copy_count = big_core_copy_count;
      this->tail_copy_size = big_core_tail_copy_size;
      this->tail_copy_len = big_core_tail_copy_len;
      this->tail_copy_count = big_core_tail_copy_count;
    } else {
      this->loop_count = small_core_loop_count;
      this->copy_len = small_core_copy_len;
      this->copy_count = small_core_copy_count;
      this->tail_copy_size = small_core_tail_copy_size;
      this->tail_copy_len = small_core_tail_copy_len;
      this->tail_copy_count = small_core_tail_copy_count;
    }
    this->small_core_block_num = small_core_block_num_in;
  }

  __aicore__ inline void Process() {
    if (core_idx >= core_num) {
      return;
    }
    for (int32_t i = 0; i < loop_count; ++i) {
      CopyIn(i);
      Compute(i);
      CopyOut(i);
    }
  }

  __aicore__ inline void Init(GM_ADDR in, GM_ADDR out) {
    const uint64_t pre_big_core_num = this->core_idx < big_core_num ? core_idx : big_core_num;
    const uint64_t offset = this->core_idx * this->small_core_block_num + pre_big_core_num;
    const uint64_t block_size =  this->core_idx < big_core_num ? small_core_block_num + 1 : small_core_block_num;
    inGm.SetGlobalBuffer((__gm__ float *)in + offset, block_size);
    outGm.SetGlobalBuffer((__gm__ float *)out + offset, block_size);

    pipe.InitBuffer(inQue, BUFFER_NUM, buffer_size);
    pipe.InitBuffer(outQue, BUFFER_NUM, buffer_size);
  }

private:
  __aicore__ inline void CopyIn(uint32_t idx) {
    // TODO
  }

  __aicore__ inline void CopyOut(uint32_t idx) {
    // TODO
  }

  __aicore__ inline void Compute(uint32_t idx) {
    // TODO
  }

  AscendC::TPipe pipe;
  AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQue;
  AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQue;
  AscendC::GlobalTensor<float> inGm;
  AscendC::GlobalTensor<float> outGm;

  __gm__ float *__restrict__ gm_in{nullptr};
  __gm__ float *__restrict__ gm_out{nullptr};

  uint32_t core_idx{0};
  uint32_t core_num{0};
  uint32_t big_core_num{0};

  uint64_t buffer_num{0};
  uint64_t buffer_size{0};
  uint64_t loop_count{0};
  uint64_t copy_len{0};
  uint64_t copy_count{0};
  uint64_t tail_copy_size{0};
  uint64_t tail_copy_len{0};
  uint64_t tail_copy_count{0};
  uint64_t small_core_block_num{0};
};

extern "C" __global__ __aicore__ void move_to(GM_ADDR in, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  GET_TILING_DATA(tiling_data, tiling)
  const uint64_t core_num = tiling_data.core_num;
  const uint64_t buffer_num = tiling_data.buffer_num;
  const uint64_t buffer_size = tiling_data.buffer_size;
  const uint64_t big_core_num = tiling_data.big_core_num;
  const uint64_t big_core_loop_count = tiling_data.big_core_loop_count;
  const uint64_t big_core_copy_len = tiling_data.big_core_copy_len;
  const uint64_t big_core_copy_count = tiling_data.big_core_copy_count;
  const uint64_t big_core_tail_copy_size = tiling_data.big_core_tail_copy_size;
  const uint64_t big_core_tail_copy_len = tiling_data.big_core_tail_copy_len;
  const uint64_t big_core_tail_copy_count = tiling_data.big_core_tail_copy_count;
  const uint64_t small_core_loop_count = tiling_data.small_core_loop_count;
  const uint64_t small_core_copy_len = tiling_data.small_core_copy_len;
  const uint64_t small_core_copy_count = tiling_data.small_core_copy_count;
  const uint64_t small_core_tail_copy_size = tiling_data.small_core_tail_copy_size;
  const uint64_t small_core_tail_copy_len = tiling_data.small_core_tail_copy_len;
  const uint64_t small_core_tail_copy_count = tiling_data.small_core_tail_copy_count;
  const uint64_t small_core_block_num = tiling_data.small_core_block_num;

  MoveTo op;
  op.setTiling(core_num, buffer_num, buffer_size, big_core_num, big_core_loop_count, big_core_copy_len, big_core_copy_count,
               big_core_tail_copy_size, big_core_tail_copy_len, big_core_tail_copy_count, small_core_loop_count,
               small_core_copy_len, small_core_copy_count, small_core_tail_copy_size, small_core_tail_copy_len,
               small_core_tail_copy_count, small_core_block_num);
  op.Init(in, out);
  op.Process();
}