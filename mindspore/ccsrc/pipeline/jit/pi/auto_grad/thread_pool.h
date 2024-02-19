/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_JIT_GRAPH_THREAD_POOL_H_
#define MINDSPORE_JIT_GRAPH_THREAD_POOL_H_

#include <mutex>
#include <queue>
#include <functional>
#include <future>
#include <thread>
#include <utility>
#include <vector>
#include <sched.h>
#include <atomic>
#include <iostream>
#include <unordered_set>

namespace mindspore {
namespace jit {
namespace graph {
std::atomic_int num(0);
template <typename T>
class ThreadSafeQueue {
 private:
  std::queue<T> thread_queue;
  std::mutex thread_mutex;

 public:
  ThreadSafeQueue() = default;

  ThreadSafeQueue(ThreadSafeQueue &&other){};

  ~ThreadSafeQueue(){};

  bool empty() {
    std::unique_lock<std::mutex> lock(thread_mutex);
    return thread_queue.empty();
  }

  int size() {
    std::unique_lock<std::mutex> lock(thread_mutex);
    return thread_queue.size();
  }

  void enqueue(T &&t) {
    std::unique_lock<std::mutex> lock(thread_mutex);
    thread_queue.emplace(std::move(t));
  }

  bool dequeue(T &t) {
    std::unique_lock<std::mutex> lock(thread_mutex);
    if (thread_queue.empty()) return false;
    t = std::move(thread_queue.front());
    thread_queue.pop();
    return true;
  }
};

class ThreadPool {
 private:
  class Task {
   private:
    int thread_id;
    ThreadPool *thread_pool;

   public:
    Task(ThreadPool *pool, const int id) : thread_pool(pool), thread_id(id) {}

    void operator()() {
      std::function<void()> func;
      bool dequeued;
      while (!thread_pool->thread_shutdown) {
        {
          std::unique_lock<std::mutex> lock(thread_pool->thread_conditional_mutex);
          if (thread_pool->thread_queue.empty()) {
            thread_pool->thread_conditional_lock.wait(lock);
          }
          dequeued = thread_pool->thread_queue.dequeue(func);
        }
        if (dequeued) {
          func();
          num--;
        }
      }
    }
  };

  bool thread_shutdown;
  ThreadSafeQueue<std::function<void()>> thread_queue;
  std::vector<std::thread> thread_threads;
  std::mutex thread_conditional_mutex;
  std::condition_variable thread_conditional_lock;

 public:
  ThreadPool(const int n_threads = 4) : thread_threads(std::vector<std::thread>(n_threads)), thread_shutdown(false) {}
  ThreadPool(const ThreadPool &) = delete;
  ThreadPool(ThreadPool &&) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;
  ThreadPool &operator=(ThreadPool &&) = delete;

  ~ThreadPool() {
    thread_shutdown = true;
    thread_conditional_lock.notify_all();
    for (int i = 0; i < thread_threads.size(); ++i) {
      if (thread_threads.at(i).joinable()) {
        thread_threads.at(i).join();
      }
    }
  }

  void init() {
    for (int i = 0; i < thread_threads.size(); ++i) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(i % std::thread::hardware_concurrency(), &cpuset);
      if (sched_setaffinity(thread_threads[i].native_handle(), sizeof(cpu_set_t), &cpuset) != 0) {
        throw std::runtime_error("Cannot set cpu affinity.");
      }
      thread_threads.at(i) = std::thread(Task(this, i));
    }
  }

  void submit(std::function<void()> wrapper_func) {
    thread_queue.enqueue(wrapper_func);
    thread_conditional_lock.notify_one();
  }
};

class ParallelExecutor {
 public:
  ParallelExecutor(int n_threads) : threadpool(n_threads), task_id(0) {}
  ~ParallelExecutor() = default;

  int find(std::unordered_map<int, std::function<void()>> &tasks, std::function<void()> &task) {
    for (auto t : tasks) {
      if (t.secend == task) {
        return t.first;
      }
    }
    return -1;
  }

  // 任务完成后，更新依赖关系的入度
  void taskCompleted(int task) {
    auto it = tasks_dep.find(task);
    if (it != tasks.end()) {
      for (int dependency : it->second) {
        --inDegree[dependency];
      }
    }
    tasks.erase(task);
    tasks_dep(task);
    inDegree.erase(task);
  }

  // 获取入度为0的任务
  std::vector<int> getReadyTasks() {
    std::vector<int> res;
    for (auto task : inDegree) {
      if (task.secend == 0) {
        res.push_back(task.first);
      }
    }
    return res;
  }

  template <typename F, typename... Args, typename F1, typename... Args1>
  void addTask(F &&f, Args &&...args, F1 &&f1, Args1 &&...args1) {
    std::function<decltype(f(args...))()> func = std::bind(std::forward<F>(f), std::forward<Args>(args)...);
    auto task_ptr = std::make_shared<std::packaged_task<decltype(f(args...))()>>(func);
    std::function<void()> wrapper_func = [task_ptr]() { (*task_ptr)(); };
    std::function<decltype(f1(args1...))()> func1 = std::bind(std::forward<F1>(f1), std::forward<Args1>(args1)...);
    auto task_ptr1 = std::make_shared<std::packaged_task<decltype(f1(args1...))()>>(func1);
    std::function<void()> wrapper_func1 = [task_ptr1]() { (*task_ptr1)(); };
    int id = find(tasks, wrapper_func);
    int id1 = find(tasks, wrapper_func1);
    if (id == -1) {
      tasks[wrapper_func] = task_id;
      id = task_id;
      task_id++;
    }
    if (id1 == -1) {
      tasks[wrapper_func1] = task_id;
      id1 = task_id;
      task_id++;
    }
    if (tasks_dep.find(id) != tasks_dep.end()) {
      tasks_dep[id].insert(id1);
    } else {
      tasks_dep[id] = std::unordered_set<int> unset{id1};
    }
    inDegree[id] += 0;
    ++inDegree[id1];
  }

  void run() {
    while (1) {
      std::vector<int> completed_task = getReadyTasks();
      num = completed_task.size();
      for (auto i : completed_task) {  // 传入线程池
        threadpool.submit(tasks[i]);
      }
      while (1) {
        if (num == 0) {
          break;
        }
      }
      for (auto i : completed_task) {
        taskCompleted(i);  // 更新依赖关系
      }
      if (tasks.empty()) {
        break;
      }
    }
  }

 private:
  ThreadPool threadPool;                                       // 线程池
  std::unordered_map<int, std::function<void()>> tasks;        // 记录任务和任务id
  std::unordered_map<int, std::unordered_set<int>> tasks_dep;  // 任务及其依赖关系
  std::unordered_map<int, int> inDegree;                       // 记录每个任务的入度
  int task_id;                                                 // 自增任务id
};

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#endif  // MINDSPORE_JIT_GRAPH_THREAD_POOL_H_
