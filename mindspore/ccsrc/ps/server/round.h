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

#ifndef MINDSPORE_CCSRC_PS_SERVER_ROUND_H_
#define MINDSPORE_CCSRC_PS_SERVER_ROUND_H_

#include <memory>
#include <string>
#include "ps/common/common.h"
#include "ps/server/iteration_timer.h"
#include "ps/core/communicator/communicator_base.h"
#include "ps/server/kernel/round/round_kernel.h"
#include "ps/core/communicator/task_executor.h"

namespace mindspore {
namespace ps {
class Round {
 public:
  Round(const std::string &name, bool check_timeout = true, size_t timeout_duration = 3000, size_t required_cnt = 8,
        bool check_cnt = false);
  ~Round() = default;

  void Init(std::shared_ptr<core::CommunicatorBase> comm, TimeOutCb timeout_cb, FinishIterCb finish_iter_cb);
  void RegistKernel(std::shared_ptr<RoundKernel> kernel);
  void Run(std::shared_ptr<core::MessageHandler> msg);
  void Reset();
  std::string &name();
  size_t required_cnt();
  size_t timeout_duration();

 private:
  void OnFirstCnt(std::shared_ptr<core::MessageHandler> msg);
  void OnEnoughCnt(std::shared_ptr<core::MessageHandler> msg);

  std::string name_;
  bool check_timeout_;
  size_t timeout_duration_;
  size_t cnt_;
  size_t required_cnt_;
  bool check_cnt_;
  std::shared_ptr<core::CommunicatorBase> comm_;
  std::shared_ptr<RoundKernel> kernel_;
  std::shared_ptr<IterationTimer> iter_timer_;
  StopTimerCb stop_timer_cb_;
  FinishIterCb finish_iter_cb_;
  FinalizeCb finalize_cb_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_ROUND_H_
