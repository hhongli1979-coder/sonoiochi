/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ps/server/kernel/round/round_kernel.h"
#include <mutex>
#include <queue>
#include <chrono>
#include <thread>
#include <utility>
#include <string>
#include <vector>

namespace mindspore {
namespace ps {
RoundKernel::RoundKernel()
    : reason_(""),
      duration_for_scaling_(kElasticScalingTimeWindow),
      elastic_scaling_state_(ElasticScalingState::kInit) {
  release_thread_ = std::thread([&]() {
    while (true) {
      std::unique_lock<std::mutex> release_lock(release_mtx_);
      if (heap_data_to_release_.empty()) {
        release_lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      auto addr_ptr = heap_data_to_release_.front();
      heap_data_to_release_.pop();
      release_lock.unlock();

      std::unique_lock<std::mutex> heap_data_lock(heap_data_mtx_);
      if (heap_data_.count(addr_ptr) == 0) {
        MS_LOG(ERROR) << "The persistent data is not stored.";
        return;
      }
      heap_data_[addr_ptr].reset(nullptr);
      heap_data_.erase(heap_data_.find(addr_ptr));
    }
  });
  release_thread_.detach();
}

void RoundKernel::OnFirstCnt(std::shared_ptr<core::MessageHandler> msg) { return; }

void RoundKernel::OnLastCnt(std::shared_ptr<core::MessageHandler> msg) { return; }

void RoundKernel::Release(const AddressPtr addr_ptr) {
  RETURN_VOID_IF_NULL(addr_ptr);
  std::unique_lock<std::mutex> lock(release_mtx_);
  heap_data_to_release_.push(addr_ptr);
  return;
}

void RoundKernel::set_name(const std::string &name) { name_ = name; }

void RoundKernel::set_stop_timer_cb(StopTimerCb timer_stopper) { stop_timer_cb_ = timer_stopper; }

void RoundKernel::StopTimer() {
  if (!stop_timer_cb_) {
    return;
  }
  stop_timer_cb_();
  return;
}

void RoundKernel::set_finish_iter_cb(FinishIterCb finish_iter_cb) { finish_iter_cb_ = finish_iter_cb; }

void RoundKernel::FinishIter() {
  if (!finish_iter_cb_) {
    return;
  }
  finish_iter_cb_();
  return;
}

void RoundKernel::set_finalize_cb(FinalizeCb finalize_cb) { finalize_cb_ = finalize_cb; }

void RoundKernel::Finalize() {
  if (!finalize_cb_) {
    return;
  }
  finalize_cb_();
  return;
}

KernelContext &RoundKernel::kernel_context() { return KernelContext::GetInstance(); }

void RoundKernel::GenOutput(const std::vector<AddressPtr> &outputs, void *data, size_t len) {
  if (outputs.empty()) {
    MS_LOG(ERROR) << "Generating output failed. Outputs size is empty.";
    return;
  }
  std::unique_ptr<unsigned char[]> heap_array = std::make_unique<unsigned char[]>(len);
  RETURN_VOID_IF_NULL(heap_array);
  int ret = memcpy_s(heap_array.get(), len, data, len);
  if (ret != 0) {
    MS_LOG(ERROR) << "ConvertToAddrPtr memcpy_s failed.";
    return;
  }
  outputs[0]->addr = heap_array.get();
  outputs[0]->size = len;

  std::unique_lock<std::mutex> lock(heap_data_mtx_);
  heap_data_.insert(std::make_pair(outputs[0], std::move(heap_array)));
  return;
}

void RoundKernel::Barrier() { return; }

bool RoundKernel::IsInScalingProcess() {
  return elastic_scaling_state_.load() == ElasticScalingState::kGettingReady ||
         elastic_scaling_state_.load() == ElasticScalingState::kReady;
}
}  // namespace ps
}  // namespace mindspore
