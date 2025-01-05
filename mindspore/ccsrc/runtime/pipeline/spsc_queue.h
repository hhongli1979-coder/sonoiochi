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
      std::unique_lock<std::mutex> lock(mutex_);
      MS_LOG(DEBUG) << "SPSCQueue is full, wait for space";
      space_cond_.wait(lock, [this, next_tail]() { return next_tail != head_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "Wait end";
    }

    // Save date to current tail position and update tail_ to next position.
    buffer_[current_tail] = value;
    tail_.store(next_tail, std::memory_order_release);

    data_cond_.notify_one();
    MS_LOG(DEBUG) << "Notify data condvar";
  }

  void Dequeue() {
    std::size_t current_head = head_.load(std::memory_order_relaxed);
    if (current_head == tail_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(mutex_);
      MS_LOG(DEBUG) << "SPSCQueue is empty, wait for data";
      data_cond_.wait(lock, [this, current_head]() { return current_head != tail_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "Wait end";
    }

    // Free memory when task is finished.
    buffer_[current_head] = nullptr;
    head_.store((current_head + 1) % Capacity, std::memory_order_release);

    space_cond_.notify_one();
    MS_LOG(DEBUG) << "Notify space condvar";

    if (IsEmpty()) {
      // Many thread will call Wait. Need to weak all thread in waiting.
      wait_cond_.notify_all();
      MS_LOG(DEBUG) << "SPSC is empty, notify all";
    }
  }

  const T &Head() {
    std::size_t current_head = head_.load(std::memory_order_acquire);
    if (current_head == tail_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(mutex_);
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
      std::unique_lock<std::mutex> lock(mutex_);
      MS_LOG(DEBUG) << "Wait for SPSCQueue empty";
      wait_cond_.wait(lock, [this]() { return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire); });
      MS_LOG(DEBUG) << "SPSCQueue is empty now, wait condvar weakup";
    }
  }

 private:
  std::array<T, Capacity> buffer_;
  alignas(64) std::atomic<std::size_t> head_;
  alignas(64) std::atomic<std::size_t> tail_;
  std::mutex mutex_;
  std::condition_variable data_cond_;
  std::condition_variable space_cond_;
  std::condition_variable wait_cond_;
};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_SPSC_QUEUE_H_
