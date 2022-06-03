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

#include "plugin/device/cpu/hal/hardware/allreduce_impl.h"

#include <vector>
#include <functional>
#include <memory>
#include <numeric>

namespace mindspore {
namespace device {
namespace cpu {
namespace {
constexpr size_t kWaitTimeout = 30;
}  // namespace

bool AllReduceLauncher::Initialize() {
  MS_EXCEPTION_IF_NULL(node_);
  rank_id_ = node_->rank_id();

  const auto &cluster_ctx = distributed::cluster::ClusterContext::instance();
  MS_EXCEPTION_IF_NULL(cluster_ctx);
  node_role_ = cluster_ctx->node_role();
  rank_size_ = IntToSize(cluster_ctx->node_num(cluster_ctx->node_role()));

  return true;
}

bool AllReduceLauncher::Finalize() {
  MS_EXCEPTION_IF_NULL(node_);
  return node_->Finalize();
}

bool AllReduceLauncher::Execute(const void *input_data, void *const output_data, size_t data_size) const {
  MS_EXCEPTION_IF_NULL(input_data);
  MS_EXCEPTION_IF_NULL(output_data);
  // If node is scheduler, don't need to participate in the reduction.
  if (node_role_ == distributed::kEnvRoleOfScheduler) {
    return true;
  }
  size_t data_num = data_size / sizeof(float);
  if (data_num < rank_size_) {
    MS_LOG(DEBUG) << "AllReduceLauncher executes ReduceBroadcastAllReduce algorithm on the rank " << rank_id_;
    return ReduceBroadcastAllReduce(input_data, output_data, data_size);
  }
  // If the data number is not less than the node number, the RingAllReduce algorithm is used.
  MS_LOG(DEBUG) << "AllReduceLauncher executes RingAllReduce algorithm on the rank " << rank_id_;
  return RingAllReduce(input_data, output_data, data_size);
}

bool AllReduceLauncher::RingAllReduce(const void *input_data, void *const output_data, size_t data_size) const {
  int memcpy_ret = memcpy_s(output_data, data_size, input_data, data_size);
  if (memcpy_ret != EOK) {
    MS_LOG(ERROR) << "RingAllReduce memcpy_s input_data error, errorno(" << memcpy_ret << ")";
    return false;
  }
  size_t data_num = data_size / sizeof(float);
  size_t chunk_size = data_num / rank_size_;
  size_t remainder_size = data_num % rank_size_;
  std::vector<size_t> chunk_sizes(rank_size_, chunk_size);
  // The rest of the data should be assigned to each chunk.
  for (size_t i = 0; i < remainder_size; i++) {
    chunk_sizes[i]++;
  }
  // Store offsets to get every data chunk's address.
  std::vector<size_t> chunk_offset;
  for (size_t i = 0; i < rank_size_; i++) {
    size_t ofs =
      std::accumulate(chunk_sizes.begin(), chunk_sizes.begin() + SizeToLong(i), size_t(0), std::plus<size_t>());
    chunk_offset.push_back(ofs);
  }

  auto *output_buff = reinterpret_cast<float *>(output_data);
  uint32_t send_to_rank = SizeToUint((rank_id_ + 1) % rank_size_);
  uint32_t rec_from_rank = SizeToUint((rank_id_ - 1 + rank_size_) % rank_size_);
  MS_LOG(INFO) << "AllReduce data_num:" << data_num << ", rank_size_:" << rank_size_ << ", rank_id_:" << rank_id_
               << ", chunk_size:" << chunk_size << ", remainder_size:" << remainder_size
               << ", chunk_sizes:" << chunk_sizes << ", send_to_rank:" << send_to_rank
               << ", rec_from_rank:" << rec_from_rank;

  // Ring ReduceScatter.
  MS_LOG(DEBUG) << "Start Ring ReduceScatter.";
  for (size_t i = 0; i < rank_size_ - 1; i++) {
    // Step 1: Async send data to next rank.
    size_t send_chunk_index = (rank_id_ - i + rank_size_) % rank_size_;
    float *send_chunk = output_buff + chunk_offset[send_chunk_index];

    node_->SendAsync(send_to_rank, send_chunk, chunk_sizes[send_chunk_index] * sizeof(float));

    // Step 2: Async receive data to next rank and wait until it's done.
    size_t rec_chunk_index = (rank_id_ - i - 1 + rank_size_) % rank_size_;
    float *rec_chunk = output_buff + chunk_offset[rec_chunk_index];
    MS_LOG(INFO) << "Ring ReduceScatter send_to_rank:" << send_to_rank << ", rec_from_rank:" << rec_from_rank
                 << ", send data_num:" << chunk_sizes[send_chunk_index]
                 << ", rec data_num:" << chunk_sizes[rec_chunk_index] << ", iteration:" << i;

    MessageBase *message = nullptr;
    if (!node_->Receive(rec_from_rank, &message)) {
      MS_LOG(ERROR) << "Failed to receive data from rank " << rec_from_rank;
      return false;
    }

    // Step 3: Reduce the data, so we can overlap the time cost of send.
    MS_EXCEPTION_IF_NULL(message);
    const auto *tmp_data = reinterpret_cast<float *>(message->body.data());
    for (size_t j = 0; j < chunk_sizes[rec_chunk_index]; j++) {
      rec_chunk[j] += tmp_data[j];
    }
    delete message;
    message = nullptr;

    // Step 4: Wait until send is done.
    if (!node_->WaitForSend(send_to_rank)) {
      MS_LOG(ERROR) << "Ring ReduceScatter wait sending to rank " << send_to_rank << " failed, current rank id: " << rank_id_;
      return false;
    }
  }
  MS_LOG(DEBUG) << "End Ring ReduceScatter.";

  // Ring AllGather.
  MS_LOG(DEBUG) << "Start Ring AllGather.";
  for (size_t i = 0; i < rank_size_ - 1; i++) {
    size_t send_chunk_index = (rank_id_ - i + 1 + rank_size_) % rank_size_;
    float *send_chunk = output_buff + chunk_offset[send_chunk_index];

    node_->SendAsync(send_to_rank, send_chunk, chunk_sizes[send_chunk_index] * sizeof(float));

    size_t rec_chunk_index = (rank_id_ - i + rank_size_) % rank_size_;
    float *rec_chunk = output_buff + chunk_offset[rec_chunk_index];
    MS_LOG(INFO) << "Ring AllGather send_to_rank:" << send_to_rank << ", rec_from_rank:" << rec_from_rank
                 << ", send data_num:" << chunk_sizes[send_chunk_index]
                 << ", rec data_num:" << chunk_sizes[rec_chunk_index] << ", iteration:" << i;

    MessageBase *message = nullptr;
    if (!node_->Receive(rec_from_rank, &message)) {
      MS_LOG(ERROR) << "Failed to receive data from rank " << rec_from_rank;
      return false;
    }

    MS_EXCEPTION_IF_NULL(message);
    memcpy_ret =
      memcpy_s(rec_chunk, chunk_sizes[rec_chunk_index] * sizeof(float), message->body.data(), message->body.length());
    if (memcpy_ret != 0) {
      MS_LOG(ERROR) << "Ring AllGather memcpy_s received data error, errorno(" << memcpy_ret << ")";
      return false;
    }
    delete message;
    message = nullptr;

    if (!node_->WaitForSend(send_to_rank)) {
      MS_LOG(ERROR) << "RingAllReduce wait sending to rank " << send_to_rank << " failed.";
      return false;
    }
  }
  MS_LOG(DEBUG) << "End Ring AllGather.";
  return true;
}

bool AllReduceLauncher::ReduceBroadcastAllReduce(const void *input_data, void *const output_data,
                                                 size_t data_size) const {
  int memcpy_ret = memcpy_s(output_data, data_size, input_data, data_size);
  if (memcpy_ret != EOK) {
    MS_LOG(ERROR) << "ReduceBroadcastAllReduce memcpy_s input_data error, errorno(" << memcpy_ret << ")";
    return false;
  }
  size_t data_num = data_size / sizeof(float);
  float *output_buff = reinterpret_cast<float *>(output_data);
  // Reduce data to rank 0 process.
  MS_LOG(DEBUG) << "Start Reduce to rank 0 process.";
  if (rank_id_ == 0) {
    for (uint32_t i = 1; i < rank_size_; i++) {
      MS_LOG(DEBUG) << "Reduce rank 0 receive from rank " << i;

      MessageBase *message = nullptr;
      if (!node_->Receive(i, &message)) {
        MS_LOG(ERROR) << "Failed to receive message from rank: " << i << " for reducing";
      }

      MS_EXCEPTION_IF_NULL(message);
      const auto *tmp_data = reinterpret_cast<float *>(message->body.data());
      for (size_t j = 0; j < data_num; j++) {
        output_buff[j] += tmp_data[j];
      }

      delete message;
      message = nullptr;
    }
  } else {
    MS_LOG(DEBUG) << "Reduce send data to rank 0 process.";

    const size_t rank_id = 0;
    node_->SendAsync(rank_id, const_cast<void *>(input_data), data_num * sizeof(float));
    if (!node_->WaitForSend(rank_id)) {
      MS_LOG(ERROR) << "Reduce wait sending to rank " << rank_id << " failed.";
    }
  }
  MS_LOG(DEBUG) << "End Reduce.";

  // Broadcast data to not rank 0 process.
  MS_LOG(DEBUG) << "Start broadcast from rank 0 to other processes.";
  if (rank_id_ == 0) {
    for (uint32_t i = 1; i < rank_size_; i++) {
      MS_LOG(DEBUG) << "Broadcast data to process " << i;

      node_->SendAsync(i, output_buff, data_num * sizeof(float));
      if (!node_->WaitForSend(i)) {
        MS_LOG(ERROR) << "Failed to send message to rank: " << i << " for broadcast";
        ;
      }
    }
  } else {
    MS_LOG(DEBUG) << "Broadcast receive from rank 0.";

    const size_t rank_id = 0;
    MessageBase *message = nullptr;
    if (!node_->Receive(rank_id, &message)) {
      MS_LOG(ERROR) << "Failed to receive message from rank: " << rank_id << " for broadcast";
    }

    MS_EXCEPTION_IF_NULL(message);
    memcpy_ret = memcpy_s(output_buff, data_num * sizeof(float), message->body.data(), message->body.length());
    if (memcpy_ret != 0) {
      MS_LOG(ERROR) << "Broadcast memcpy_s received data error, errorno(" << memcpy_ret << ")";
      return false;
    }

    delete message;
    message = nullptr;
  }
  MS_LOG(DEBUG) << "End broadcast.";
  return true;
}
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
