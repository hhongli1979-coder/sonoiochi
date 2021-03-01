/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MKL_THREADPOOL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MKL_THREADPOOL_H_

#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "mkldnn.hpp"
#include "dnnl_threadpool_iface.hpp"
#include "common/thread_pool.h"

namespace mindspore {
namespace kernel {

using dnnl::threadpool_interop::threadpool_iface;
// Divide 'n' units of work equally among 'teams' threads. If 'n' is not
// divisible by 'teams' and has a remainder 'r', the first 'r' teams have one
// unit of work more than the rest. Returns the range of work that belongs to
// the team 'tid'.
// Parameters
//   n        Total number of jobs.
//   team     Number of workers.
//   tid      Current thread_id.
//   n_start  start of range operated by the thread.
//   n_end    end of the range operated by the thread.

template <typename T, typename U>
inline void balance211(T n, U team, U tid, T *n_start, T *n_end) {
  if (team <= 1 || n == 0) {
    *n_start = 0;
    *n_end = n;
    return;
  }
  T min_per_team = n / team;
  T remainder = n - min_per_team * team;  // i.e., n % teams.
  *n_start = tid * min_per_team + std::min(tid, remainder);
  *n_end = *n_start + min_per_team + (tid < remainder);
}

struct MklDnnThreadPool : public threadpool_iface {
  MklDnnThreadPool() { thread_pool_interface_ = &common::ThreadPool::GetInstance();};

  virtual int get_num_threads() const override { 
    return thread_pool_interface_->GetSyncRunThreadNum(); 
  }
  virtual bool get_in_parallel() const override { 
    return (thread_pool_interface_->CurrentThreadId() != -1) ? true : false; 
  }
  virtual uint64_t get_flags() const override { return ASYNCHRONOUS; }
  virtual void parallel_for(int n, const std::function<void(int, int)> &fn) override {
    // Should never happen (handled by DNNL)
    if (n == 0) return;

    // Should never happen (handled by DNNL)
    if (n == 1) {
      fn(0, 1);
      return;
    }

    int nthr = get_num_threads();
    int njobs = std::min(n, nthr);
    bool balance = (nthr < n);
//    for (int i = 0; i < njobs; i++) {
//      eigen_interface_->ScheduleWithHint(
//        [balance, i, n, njobs, fn]() {
//          if (balance) {
//            int start, end;
//            balance211(n, njobs, i, &start, &end);
//            for (int j = start; j < end; j++) fn(j, n);
//          } else {
//            fn(i, n);
//          }
//        },
//        i, i + 1);
//    }
    std::vector<common::Task> tasks;
    for (int i = 0; i < njobs; i++) {
      auto task = [balance, i, n, njobs, fn]() {
        if (balance) {
          int start, end;
          balance211(n, njobs, i, &start, &end);
          for (int j = start; j < end; j++) fn(j, n);
        } else {
          fn(i, n);
        }
        return common::SUCCESS;
      };
      tasks.emplace_back(task);
    }
    thread_pool_interface_->SyncRun(tasks);
  }
  ~MklDnnThreadPool() {}

 private:
  common::ThreadPool *thread_pool_interface_ = nullptr;
};

class MklDnnThreadPoolWrapper {
 public:
  static MklDnnThreadPoolWrapper &GetInstance() {
    static MklDnnThreadPoolWrapper instance_;
    return instance_;
  }
  MklDnnThreadPool *CreateThreadPoolPtr() {
//    mutex_lock l(m_);
//    if (threadpool_map_.empty() || threadpool_map_.find(ctx->device()) == threadpool_map_.end()) {
//      auto tp_iface = new MklDnnThreadPool();
//      threadpool_map_.emplace(std::make_pair(ctx->device(), tp_iface));
//      return tp_iface;
//    } else {
//      auto entry = threadpool_map_.find(ctx->device());
//      return entry->second;
//    }
    if (thread_pool_ptr == nullptr) {
      thread_pool_ptr = new MklDnnThreadPool();
    }
    return thread_pool_ptr;
  }

 private:
//  mutex m_;
//  std::unordered_map<DeviceBase *, MklDnnThreadPool *> threadpool_map_;
  MklDnnThreadPool *thread_pool_ptr = nullptr;
  MklDnnThreadPoolWrapper() {}
  MklDnnThreadPoolWrapper(const MklDnnThreadPoolWrapper &) = delete;
  MklDnnThreadPoolWrapper &operator=(const MklDnnThreadPoolWrapper &) = delete;
//  ~MklDnnThreadPoolWrapper() {
//    for (auto &tp : threadpool_map_) {
//      delete tp.second;
//    }
//  }
};

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_MKL_THREADPOOL_H_
