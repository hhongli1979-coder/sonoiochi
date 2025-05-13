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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_ASYNC_HQUEUE_LF_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_ASYNC_HQUEUE_LF_H_

#include <queue>
#include <memory>
#include <thread>
#include <mutex>
#include <string>
#include <utility>
#include <unordered_map>
#include <functional>
#include <condition_variable>

#include "runtime/pipeline/visible.h"
// #include "runtime/pipeline/task/task.h"
// #include "thread/hqueue.h"
#include "utils/log_adapter.h"
#include <atomic>
// #include <optional>
#include <stdexcept>
// #include <cstddef>
#ifndef USE_HQUEUE
#define USE_HQUEUE
#endif

namespace mindspore {
namespace runtime {

template <typename T, size_t Capacity>
class LockFreeQueue {
 public:
  LockFreeQueue() : m_head(0), m_tail(0), m_spinEnabled(true), m_closed(false) {}

  ~LockFreeQueue() {
    close();
    clear();
  }

  // 禁用拷贝构造和赋值
  LockFreeQueue(const LockFreeQueue &) = delete;
  LockFreeQueue &operator=(const LockFreeQueue &) = delete;

  // 设置是否使用自旋锁模式
  void setSpinEnabled(bool enabled) {
    m_spinEnabled.store(enabled, std::memory_order_release);
    if (!enabled) {
      // 唤醒所有等待的线程
      m_cv.notify_all();
    }
  }

  // 关闭队列，停止所有操作
  void close() {
    m_closed.store(true, std::memory_order_release);
    m_cv.notify_all();
  }

  // 检查队列是否已关闭
  bool isClosed() const { return m_closed.load(std::memory_order_acquire); }

  // 清空队列并销毁所有元素
  void clear() {
    while (!empty()) {
      pop();
    }
  }

  // 检查队列是否为空
  bool empty() const { return m_head.load(std::memory_order_acquire) == m_tail.load(std::memory_order_acquire); }

  // 尝试推送元素到队列
  template <typename... Args>
  bool tryPush(Args &&... args) {
    if (m_closed.load(std::memory_order_acquire)) return false;

    size_t head = m_head.load(std::memory_order_acquire);
    size_t next_head = increment(head);

    // 检查队列是否已满
    if (next_head == m_tail.load(std::memory_order_acquire)) return false;

    // 尝试原子地更新head指针
    if (!m_head.compare_exchange_weak(head, next_head, std::memory_order_acq_rel)) return false;

    // 在获取的位置构造元素
    new (&m_data[head]) T(std::forward<Args>(args)...);

    // 通知可能正在等待的消费者
    if (!m_spinEnabled.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_cv.notify_all();  // 唤醒所有等待的线程
    }

    return true;
  }

  // 阻塞式推送元素到队列（支持反压）
  template <typename... Args>
  bool push(Args &&... args) {
    if (m_closed.load(std::memory_order_acquire)) {
      MS_LOG(ERROR) << "The queue is closed, can not push task";
      return false;
    }

    while (true) {
      // 尝试快速push
      if (tryPush(std::forward<Args>(args)...)) return true;

      // 检查队列是否已满
      if (increment(m_head.load(std::memory_order_acquire)) == m_tail.load(std::memory_order_acquire)) {
        // 队列已满，检查是否需要自旋或等待
        if (!m_spinEnabled.load(std::memory_order_acquire)) {
          // 非自旋模式，使用条件变量等待
          std::unique_lock<std::mutex> lock(m_mutex);
          // 再次检查条件，避免虚假唤醒
          if (increment(m_head.load(std::memory_order_acquire)) == m_tail.load(std::memory_order_acquire)) {
            m_cv.wait(lock, [this] {
              return !m_spinEnabled.load(std::memory_order_relaxed) &&
                     (m_closed.load(std::memory_order_relaxed) ||
                      increment(m_head.load(std::memory_order_relaxed)) != m_tail.load(std::memory_order_relaxed));
            });
          }
          // 唤醒后继续尝试
          continue;
        }
      }

      // 队列未满但CAS失败，或者需要自旋，让出CPU
      std::this_thread::yield();
    }
  }

  // 访问队列头部元素（不弹出）
  // 如果队列为空，根据m_spinEnabled的值进行自旋或等待
  // 返回指向头部元素的指针，队列为空时返回nullptr
  T *front() {
    while (true) {
      // 快速检查队列是否非空
      if (!empty()) {
        return reinterpret_cast<T *>(&m_data[m_tail.load(std::memory_order_acquire)]);
      }

      // 队列为空，检查队列是否已关闭
      if (m_closed.load(std::memory_order_acquire)) {
        return nullptr;
      }

      // 队列为空但未关闭，根据自旋标志决定行为
      if (!m_spinEnabled.load(std::memory_order_acquire)) {
        // 非自旋模式，使用条件变量等待
        std::unique_lock<std::mutex> lock(m_mutex);
        // 再次检查条件，避免虚假唤醒
        if (m_tail.load(std::memory_order_acquire) == m_head.load(std::memory_order_acquire)) {
          m_cv.wait(lock, [this] {
            return !m_spinEnabled.load(std::memory_order_relaxed) &&
                   (m_closed.load(std::memory_order_relaxed) ||
                    m_tail.load(std::memory_order_relaxed) != m_head.load(std::memory_order_relaxed));
          });
        }
        // 唤醒后继续循环
        continue;
      }

      // 需要自旋，让出CPU
      std::this_thread::yield();
    }
  }

  // 访问队列头部元素（不弹出）- 常量版本
  const T *front() const { return const_cast<LockFreeQueue *>(this)->front(); }

  // 从队列中弹出元素（销毁元素但不返回）
  // 如果队列为空，根据m_spinEnabled的值进行自旋或等待
  void pop() {
    while (true) {
      T *item = front();
      if (item != nullptr) {
        // 显式调用析构函数
        item->~T();

        // 更新tail指针
        m_tail.store(increment(m_tail.load(std::memory_order_acquire)), std::memory_order_release);
        return;
      }

      // 队列为空且已关闭
      if (m_closed.load(std::memory_order_acquire)) {
        return;
      }

      // 队列为空但未关闭，继续等待
    }
  }

 private:
  // 循环缓冲区大小（使用2的幂以优化取模运算）
  static constexpr size_t BufferSize = Capacity + 1;

  // 计算循环索引
  size_t increment(size_t idx) const { return (idx + 1) % BufferSize; }

  // 存储元素的缓冲区
  alignas(64) T m_data[BufferSize];

  // 头指针（下一个可写入的位置）
  alignas(64) std::atomic<size_t> m_head;

  // 尾指针（下一个可读取的位置）
  alignas(64) std::atomic<size_t> m_tail;

  // 是否启用自旋锁
  std::atomic<bool> m_spinEnabled;

  // 队列是否已关闭
  std::atomic<bool> m_closed;

  // 条件变量和互斥锁（用于非自旋模式）
  std::condition_variable m_cv;
  std::mutex m_mutex;
};

/* Thread status */
// constexpr int kThreadBusy = 0;  // busy, the thread is running task
// constexpr int kThreadIdle = 1;  // idle, the thread is waiting
// Create a new thread to execute the tasks in the queue sequentially.
class RUNTIME_PIPELINE_EXPORT AsyncHqueueLF {
 public:
  explicit AsyncHqueueLF(std::string name) : name_(std::move(name)) {}
  virtual ~AsyncHqueueLF();

  // Init resource
  void Init();

  // Add task to the end of the queue.
  template <typename... Args>
  void Push(Args &&... args) {
    // For process fork will cause thread confusion
    if (!init_) {
      Init();
      init_ = true;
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
  std::mutex task_mutex_;
  // std::unique_ptr<std::condition_variable> task_cond_var_{nullptr};
  std::string name_;

 private:
  void ClearTaskWithException();
  LockFreeQueue<std::function<void()>, 1024> tasks_queue_;
  bool init_{false};
  bool alive_{true};
  // bool stop_{false};
  // std::atomic_int status_{kThreadBusy};
  // size_t spin_count_{0};
  // std::exception_ptr e_ptr_{nullptr};
};
using AsyncHqueueLFPtr = std::unique_ptr<AsyncHqueueLF>;
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_ASYNC_HQUEUE_LF_H_
