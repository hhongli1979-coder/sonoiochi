/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_SPSC_QUEUE_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_SPSC_QUEUE_H_
#include <atomic>
#include <condition_variable>
#include "utils/log_adapter.h"

namespace mindspore {

template <typename T, std::size_t Capacity>
class SPSCQueue {
 public:
  SPSCQueue() : head_(0), tail_(0) {}

  void Enqueue(const T &value) {
    std::size_t current_tail = tail_.load(std::memory_order_relaxed);
    std::size_t next_tail = (current_tail + 1) % Capacity;

    // The queue is full.
    if (next_tail == head_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(space_mutex_);
      MS_LOG(DEBUG) << "SPSCQueue is full, wait for space";
      space_cond_.wait(lock, [this, next_tail]() { return next_tail != head_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "Wait end";
    }

    // Save date to current tail position and update tail_ to next position.
    buffer_[current_tail] = value;
    tail_.store(next_tail, std::memory_order_release);

    std::unique_lock<std::mutex> lock(data_mutex_);
    data_cond_.notify_one();
    MS_LOG(DEBUG) << "Notify data condvar";
  }

  void Dequeue() {
    std::size_t current_head = head_.load(std::memory_order_relaxed);
    if (current_head == tail_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(data_mutex_);
      MS_LOG(DEBUG) << "SPSCQueue is empty, wait for data";
      data_cond_.wait(lock, [this, current_head]() { return current_head != tail_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "Wait end";
    }

    // Free memory when task is finished.
    buffer_[current_head] = nullptr;
    head_.store((current_head + 1) % Capacity, std::memory_order_release);

    std::unique_lock<std::mutex> lock(space_mutex_);
    space_cond_.notify_one();
    MS_LOG(DEBUG) << "Notify space condvar";

    if (IsEmpty()) {
      // Many thread will call Wait. Need to weak all thread in waiting.
      std::unique_lock<std::mutex> lock(wait_mutex_);
      wait_cond_.notify_all();
      MS_LOG(DEBUG) << "SPSC is empty, notify all";
    }
  }

  const T &Head() {
    std::size_t current_head = head_.load(std::memory_order_acquire);
    if (current_head == tail_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(data_mutex_);
      MS_LOG(DEBUG) << "SPSCQueue is empty, wait for data";
      data_cond_.wait(lock, [this, current_head]() { return current_head != tail_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "Wait end";
    }

    return buffer_[current_head];
  }

  bool IsEmpty() const { return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire); }

  void Wait() {
    auto current_head = head_.load(std::memory_order_acquire);
    auto current_tail = tail_.load(std::memory_order_acquire);
    if (current_head != current_tail) {
      std::unique_lock<std::mutex> lock(wait_mutex_);
      MS_LOG(DEBUG) << "Wait for SPSCQueue empty";
      wait_cond_.wait(
        lock, [this]() { return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "SPSCQueue is empty now, wait condvar weakup";
    }
  }

 private:
  std::array<T, Capacity> buffer_;
  alignas(64) std::atomic<std::size_t> head_;
  alignas(64) std::atomic<std::size_t> tail_;

  // Waiting for data enqueue.
  std::mutex data_mutex_;
  std::condition_variable data_cond_;

  // Wait for dequeue and the queue is not full.
  std::mutex space_mutex_;
  std::condition_variable space_cond_;

  // Wait for the queue is empty and weak up.
  std::mutex wait_mutex_;
  std::condition_variable wait_cond_;
};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_SPSC_QUEUE_H_
