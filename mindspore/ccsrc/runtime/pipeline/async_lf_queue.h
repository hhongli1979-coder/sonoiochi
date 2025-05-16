/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_ASYNC_LFQUEUE_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_ASYNC_LFQUEUE_H_

#include <queue>
#include <memory>
#include <thread>
#include <mutex>
#include <string>
#include <utility>
#include <unordered_map>
#include <functional>
#include <condition_variable>
#include <new>
#include <type_traits>
#include <cstddef>
#include <thread>

#include "runtime/pipeline/visible.h"
// #include "runtime/pipeline/task/task.h"
// #include "thread/hqueue.h"
#include "utils/log_adapter.h"
#include <atomic>
// #include <optional>
// #include <cstddef>
#ifndef USE_HQUEUE
#define USE_HQUEUE
#endif

namespace mindspore {
namespace runtime {

template <typename T, size_t Capacity>
class AdaptiveMPSCQueue {
  static_assert(std::is_nothrow_move_constructible_v<T>, "T must be nothrow move constructible");
  static_assert(std::is_nothrow_destructible_v<T>, "T must be nothrow destructible");
  static_assert(Capacity > 0, "Capacity must be greater than 0");

  struct Slot {
    std::atomic<bool> ready{false};
    typename std::aligned_storage<sizeof(T), alignof(T)>::type storage;
  };

  // 缓存行对齐优化
  alignas(64) Slot buffer[Capacity];
  alignas(64) std::atomic<size_t> head{0};
  alignas(64) std::atomic<size_t> tail{0};

  // 同步控制
  alignas(64) std::atomic<bool> spin_mode{true};
  alignas(64) std::atomic<bool> running{true};
  std::mutex cv_mutex;
  // std::condition_variable not_full_cv;
  std::condition_variable not_empty_cv;

 public:
  AdaptiveMPSCQueue() = default;
  ~AdaptiveMPSCQueue() = default;

  // 禁止拷贝和移动
  AdaptiveMPSCQueue(const AdaptiveMPSCQueue &) = delete;
  AdaptiveMPSCQueue &operator=(const AdaptiveMPSCQueue &) = delete;

  // 控制接口
  void enable_spin() noexcept { spin_mode.store(true, std::memory_order_release); }
  void disable_spin() noexcept { spin_mode.store(false, std::memory_order_release); }
  bool is_spin_enabled() const noexcept { return spin_mode.load(std::memory_order_acquire); }

  void PauseQueue() { disable_spin(); }

  void ContinueQueue() {
    enable_spin();

    std::unique_lock<std::mutex> lock(cv_mutex);
    not_empty_cv.notify_one();
  }

  void stop() noexcept {
    running.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(cv_mutex);
    // not_full_cv.notify_all();
    not_empty_cv.notify_all();
  }

  void restart() noexcept { running.store(true, std::memory_order_release); }

  bool is_running() const noexcept { return running.load(std::memory_order_acquire); }

  // 状态查询
  bool empty() const noexcept { return head.load(std::memory_order_acquire) == tail.load(std::memory_order_acquire); }

  size_t size() const noexcept { return tail.load(std::memory_order_acquire) - head.load(std::memory_order_acquire); }

  constexpr size_t capacity() const noexcept { return Capacity; }

  // 多生产者推送
  template <typename... Args>
  bool push(Args &&... args) {
    if (!running.load(std::memory_order_acquire)) return false;

    size_t current_tail;
    size_t new_tail;
    Slot *current_slot;

    // 自旋尝试
    // if (spin_mode.load(std::memory_order_acquire)) {
    // for (int i = 0; i < 1000; ++i) {
    while (true) {
      if (!running.load(std::memory_order_acquire)) return false;

      if (try_push(current_tail, new_tail, current_slot, std::forward<Args>(args)...)) {
        // std::lock_guard<std::mutex> lock(cv_mutex);
        // not_empty_cv.notify_one();
        return true;
      }
      if (!spin_mode.load(std::memory_order_acquire)) {
        MS_LOG(EXCEPTION) << "The queue is in pause status, can not push task.";
      }
      // #ifdef __x86_64__
      //         __builtin_ia32_pause();
      // #endif
    }
    // }

    // 条件变量等待
    // std::unique_lock<std::mutex> lock(cv_mutex);
    // while (running.load(std::memory_order_acquire)) {
    //   if (try_push(current_tail, new_tail, current_slot, std::forward<Args>(args)...)) {
    //     not_empty_cv.notify_one();
    //     return true;
    //   }

    //   if (size() >= Capacity) {
    //     not_full_cv.wait(lock, [this] {
    //       return size() < Capacity || !running.load(std::memory_order_acquire) ||
    //              !spin_mode.load(std::memory_order_acquire);
    //     });
    //   } else if (!spin_mode.load(std::memory_order_acquire)) {
    //     std::this_thread::yield();
    //   }
    // }
    // return false;
  }

  // 单消费者弹出
  bool pop() {
    if (!running.load(std::memory_order_acquire)) return false;

    // 自旋尝试
    // if (spin_mode.load(std::memory_order_acquire)) {
    // for (int i = 0; i < 1000; ++i) {
    while (true) {
      if (!running.load(std::memory_order_acquire)) return false;

      if (try_pop()) {
        // std::lock_guard<std::mutex> lock(cv_mutex);
        // not_full_cv.notify_all();
        return true;
      }
      // if (!spin_mode.load(std::memory_order_acquire)) break;
      // #ifdef __x86_64__
      //         __builtin_ia32_pause();
      // #endif
    }
    // }

    // 条件变量等待
    // std::unique_lock<std::mutex> lock(cv_mutex);
    // while (running.load(std::memory_order_acquire)) {
    //   if (try_pop()) {
    //     not_full_cv.notify_all();
    //     return true;
    //   }

    //   if (empty()) {
    //     not_empty_cv.wait(lock, [this] {
    //       return !empty() || !running.load(std::memory_order_acquire) || !spin_mode.load(std::memory_order_acquire);
    //     });
    //   } else if (!spin_mode.load(std::memory_order_acquire)) {
    //     std::this_thread::yield();
    //   }
    // }
    // return false;
  }

  // 获取头部元素指针（无拷贝）
  T *front() noexcept {
    // 自旋尝试
    // if (spin_mode.load(std::memory_order_acquire)) {
    // for (int i = 0; i < 1000; ++i) {
    while (true) {
      if (!running.load(std::memory_order_acquire)) return nullptr;

      if (T *ptr = try_front()) {
        return ptr;
      }
      if (!spin_mode.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lock(cv_mutex);
        not_empty_cv.wait(lock, [this] {
          return !empty() || !running.load(std::memory_order_acquire) || spin_mode.load(std::memory_order_acquire);
        });
      }
      // #ifdef __x86_64__
      //         __builtin_ia32_pause();
      // #endif
    }
    // }

    // 条件变量等待
    // std::unique_lock<std::mutex> lock(cv_mutex);
    // while (running.load(std::memory_order_acquire)) {
    //   if (const T *ptr = try_front()) {
    //     return ptr;
    //   }

    // if (empty()) {
    // not_empty_cv.wait(lock, [this] {
    //   return !empty() || !running.load(std::memory_order_acquire) || spin_mode.load(std::memory_order_acquire);
    //   // return !empty() || !running.load(std::memory_order_acquire) || !spin_mode.load(std::memory_order_acquire);
    // });
    // }
    //  else if (!spin_mode.load(std::memory_order_acquire)) {
    //   std::this_thread::yield();
    // }
    // }
    // return nullptr;
  }

  // 清空队列
  //   void clear() {
  //     while (!empty()) {
  // pop();
  //     }
  //   }

 private:
  template <typename... Args>
  bool try_push(size_t &current_tail, size_t &new_tail, Slot *&slot, Args &&... args) {
    current_tail = tail.load(std::memory_order_relaxed);
    new_tail = current_tail + 1;
    if (new_tail - head.load(std::memory_order_acquire) > Capacity) {
      return false;
    }

    slot = &buffer[current_tail % Capacity];
    if (slot->ready.load(std::memory_order_acquire)) {
      return false;
    }

    if (!tail.compare_exchange_weak(current_tail, new_tail, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return false;
    }

    new (&slot->storage) T(std::forward<Args>(args)...);
    slot->ready.store(true, std::memory_order_release);
    return true;
  }

  bool try_pop() {
    const size_t current_head = head.load(std::memory_order_relaxed);
    if (current_head == tail.load(std::memory_order_acquire)) {
      return false;
    }

    Slot &slot = buffer[current_head % Capacity];
    if (!slot.ready.load(std::memory_order_acquire)) {
      return false;
    }

    reinterpret_cast<T *>(&slot.storage)->~T();
    slot.ready.store(false, std::memory_order_release);
    head.store(current_head + 1, std::memory_order_release);
    return true;
  }

  T *try_front() noexcept {
    const size_t current_head = head.load(std::memory_order_acquire);
    if (current_head == tail.load(std::memory_order_acquire)) {
      return nullptr;
    }

    Slot &slot = buffer[current_head % Capacity];
    if (!slot.ready.load(std::memory_order_acquire)) {
      return nullptr;
    }

    return reinterpret_cast<T *>(&slot.storage);
  }
};

/* Thread status */
// constexpr int kThreadBusy = 0;  // busy, the thread is running task
// constexpr int kThreadIdle = 1;  // idle, the thread is waiting
// Create a new thread to execute the tasks in the queue sequentially.
class RUNTIME_PIPELINE_EXPORT AsyncLFQueue {
 public:
  explicit AsyncLFQueue(std::string name) : name_(std::move(name)) {}
  virtual ~AsyncLFQueue();

  // Init resource
  void Init();
  bool Initialized() const { return init_; }

  // Add task to the end of the queue.
  template <typename... Args>
  void Push(Args &&... args) {
    // For process fork will cause thread confusion
    if (!init_ || worker_ == nullptr) {
      MS_LOG(EXCEPTION) << "The queue is not initialized before.";
    }
    if (!alive_) {
      // delete task;
      return;
    }
    if (!tasks_queue_.push(std::forward<Args>(args)...)) {
      MS_LOG(EXCEPTION) << "Failed to push task to queue.";
    }
    // if (status_.load() == kThreadIdle) {
    //   status_.store(kThreadBusy);
    // }
    // if (spin_count_ == kMaxSpinCount) {
    //   // cppcheck-suppress unreadVariable
    //   std::unique_lock<std::mutex> lock(task_mutex_);
    //   task_cond_var_->notify_one();
    // }
    // return true;
  }

  // Wait for all async task finish executing.
  void Wait();

  // Check if the queue is empty.
  bool Empty();

  void Pause();

  void Continue();

  // clear tasks of queue, and wait last task.
  void Clear();

  // When an exception occurs, the state needs to be reset.
  void Reset();

  // Thread join before the process exit.
  void WorkerJoin();

  // Reinit resources after fork occurs.
  void ChildAfterFork();
  void ParentBeforeFork();

  std::thread::id thread_id() const;

 protected:
  void WorkerLoop();
  void SetThreadName() const;
  std::unique_ptr<std::thread> worker_{nullptr};
  // std::unique_ptr<std::condition_variable> task_cond_var_{nullptr};
  std::string name_;

 private:
  void ClearTaskWithException();
  AdaptiveMPSCQueue<std::function<void()>, 1024> tasks_queue_;
  bool init_{false};
  bool alive_{true};
  // bool stop_{false};
  // std::atomic_int status_{kThreadBusy};
  // size_t spin_count_{0};
  // std::exception_ptr e_ptr_{nullptr};
};
using AsyncLFQueuePtr = std::unique_ptr<AsyncLFQueue>;
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_ASYNC_LFQUEUE_H_
