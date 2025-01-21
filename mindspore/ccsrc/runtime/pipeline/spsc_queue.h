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

#include <array>
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>

template <typename T, size_t Capacity>
class SPSCQueue {
 public:
  SPSCQueue() : head_(0), tail_(0) {}

  void Enqueue(const T &item) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [this]() { return !IsFullInner(); });
    buffer_[tail_] = item;
    tail_ = (tail_ + 1) % Capacity;
    not_empty_.notify_all();
  }

  T Dequeue() {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [this]() { return !IsEmptyInner(); });
    T item = buffer_[head_];
    buffer_[head_] = nullptr;
    head_ = (head_ + 1) % Capacity;
    not_full_.notify_all();

    if (IsEmptyInner()) {
      not_empty_.notify_all();
    }
    return item;
  }

  T &Head() {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [this]() { return !IsEmptyInner(); });
    return buffer_[head_];
  }

  bool IsEmpty() {
    std::unique_lock<std::mutex> lock(mutex_);
    return head_ == tail_;
  }

  bool IsFull() {
    std::unique_lock<std::mutex> lock(mutex_);
    return (tail_ + 1) % Capacity == head_;
  }

  void WaitEmpty() {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [this]() { return IsEmptyInner(); });
  }

 private:
  std::array<T, Capacity> buffer_;
  size_t head_;  // Index of the front item
  size_t tail_;  // Index where the next item will be inserted
  std::mutex mutex_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;

  bool IsFullInner() const { return (tail_ + 1) % Capacity == head_; }
  bool IsEmptyInner() const { return head_ == tail_; }
};

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_SPSC_QUEUE_H_
