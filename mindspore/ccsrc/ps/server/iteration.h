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

#ifndef MINDSPORE_CCSRC_PS_SERVER_ITERATION_H_
#define MINDSPORE_CCSRC_PS_SERVER_ITERATION_H_

#include <memory>
#include <vector>
#include "ps/common/common.h"
#include "ps/server/round.h"
#include "ps/core/communicator/communicator_base.h"
#include "ps/server/kernel_context.h"
#include "ps/core/communicator/task_executor.h"

namespace mindspore {
namespace ps {
class Iteration {
 public:
  Iteration();
  ~Iteration() = default;
  void AddRound(std::shared_ptr<Round> round);
  void InitRounds(std::shared_ptr<core::CommunicatorBase> comm, TimeOutCb time_out_cb, FinishIterCb finish_iter_cb);
  void Next();
  std::vector<std::shared_ptr<Round>> &rounds();

 private:
  std::vector<std::shared_ptr<Round>> rounds_;
  size_t iter_num_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_ITERATION_H_
