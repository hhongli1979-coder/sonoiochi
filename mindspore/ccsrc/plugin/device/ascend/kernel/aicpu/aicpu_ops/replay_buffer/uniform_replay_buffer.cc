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

#include "replay_buffer/uniform_replay_buffer.h"

#include <vector>
#include <tuple>
#include <memory>
#include <algorithm>
#include <thread>
#include "securec/include/securec.h"
#include "common/kernel_log.h"
#include "aicpu_sharder/aicpu_sharder.h"

namespace aicpu {
UniformReplayBuffer::UniformReplayBuffer(uint32_t seed, size_t capacity, const std::vector<size_t> &schema)
    : capacity_(capacity), schema_(schema) {
  generator_.seed(seed);
  fifo_replay_buffer_ = std::make_unique<FIFOReplayBuffer>(capacity, schema);
}

bool UniformReplayBuffer::Push(const std::vector<AddressPtr> &transition) {
  return fifo_replay_buffer_->Push(transition);
}

bool UniformReplayBuffer::Sample(const size_t &batch_size, const std::vector<uintptr_t> &output) {
  std::uniform_int_distribution<size_t> dist(0, fifo_replay_buffer_->size() - 1);
  for (size_t i = 0; i < batch_size; i++) {
    auto transition = fifo_replay_buffer_->GetItem(dist(generator_));
    for (size_t item_index = 0; item_index < schema_.size(); item_index++) {
      void *offset = reinterpret_cast<uint8_t *>(output[item_index]) + schema_[item_index] * i;
      auto ret = memcpy_s(offset, schema_[item_index], transition[item_index]->addr, transition[item_index]->size);
      if (ret != EOK) {
        AICPU_LOGE("memcpy_s() failed. Error code: %d.", ret);
      }
    }
  }

  return kAicpuKernelStateSucess;
}
}  // namespace aicpu
