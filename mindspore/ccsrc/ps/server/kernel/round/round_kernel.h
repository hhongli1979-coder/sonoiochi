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

#ifndef MINDSPORE_CCSRC_PS_SERVER_ROUND_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_ROUND_KERNEL_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include <queue>
#include <utility>
#include <chrono>
#include <thread>
#include <unordered_map>
#include "backend/kernel_compiler/common_utils.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "ps/common/common.h"
#include "ps/server/kernel_context.h"
#include "ps/server/counter.h"
#include "ps/server/elastic_scaling.h"
#include "ps/server/meta_storage.h"

namespace mindspore {
namespace ps {
class RoundKernel : virtual public kernel::CPUKernel {
 public:
  RoundKernel();
  virtual ~RoundKernel() = default;
  void InitKernel(const CNodePtr &kernel_node) override {}
  virtual void Init(size_t required_cnt) = 0;
  virtual bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                      const std::vector<AddressPtr> &outputs) = 0;
  virtual bool Reset() = 0;
  virtual void OnFirstCnt(std::shared_ptr<core::MessageHandler> msg);
  virtual void OnLastCnt(std::shared_ptr<core::MessageHandler> msg);

  void Release(const AddressPtr addr_ptr);
  void set_name(const std::string &name);
  void set_stop_timer_cb(StopTimerCb timer_stopper);
  void set_finish_iter_cb(FinishIterCb finish_iter_cb);
  void set_finalize_cb(FinalizeCb finalize_cb);
  // If StopTimer is called, it means this round is finished. This round's timer Stop method will be called.
  void StopTimer();
  // If FinishIter is called, it means this iteration(including all rounds) is finished. All rounds' Reset method will
  // be called.
  void FinishIter();
  // If Finalize is called, it means the communicator should be stopped and the server process can exit.
  void Finalize();
  KernelContext &kernel_context();

 protected:
  std::string name_;
  StopTimerCb stop_timer_cb_;
  FinishIterCb finish_iter_cb_;
  FinalizeCb finalize_cb_;
  size_t cur_cnt_;
  size_t required_cnt_;
  size_t iter_duration_;
  std::string reason_;
  size_t duration_for_scaling_;

  // Members below are used for allocating and releasing response data on heap.
  std::mutex release_mtx_;
  std::thread release_thread_;
  std::queue<AddressPtr> heap_data_to_release_;
  std::mutex heap_data_mtx_;
  std::unordered_map<AddressPtr, std::unique_ptr<unsigned char[]>> heap_data_;
  void GenOutput(const std::vector<AddressPtr> &outputs, void *data, size_t len);

  // Members below are used for elastic scaling logic.
  std::atomic<ElasticScalingState> elastic_scaling_state_;
  ModuleScalingBarrier barrier_;
  virtual void Barrier();
  bool IsInScalingProcess();
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_ROUND_KERNEL_H_
