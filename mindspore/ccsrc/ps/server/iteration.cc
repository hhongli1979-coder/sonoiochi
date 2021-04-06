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

#include "ps/server/iteration.h"
#include <memory>
#include <vector>
#include <numeric>
#include "ps/server/model_storage.h"

namespace mindspore {
namespace ps {
Iteration::Iteration() : iter_num_(1) { KernelContext::GetInstance().set_curr_iter_num(iter_num_); }

void Iteration::AddRound(std::shared_ptr<Round> round) {
  MS_EXCEPTION_IF_NULL(round);
  rounds_.push_back(round);
}

void Iteration::InitRounds(std::shared_ptr<core::CommunicatorBase> comm, TimeOutCb time_out_cb,
                           FinishIterCb finish_iter_cb) {
  MS_EXCEPTION_IF_NULL(comm);
  for (auto round : rounds_) {
    if (round == nullptr) {
      continue;
    }
    round->Init(comm, time_out_cb, finish_iter_cb);
  }
  size_t total_timeout_duration =
    std::accumulate(rounds_.begin(), rounds_.end(), 0,
                    [](size_t total, std::shared_ptr<Round> round) { return total + round->timeout_duration(); });
  KernelContext::GetInstance().put_value(kCtxTotalTimeoutDuration, total_timeout_duration);
}

void Iteration::Next() {
  iter_num_ = KernelContext::GetInstance().curr_iter_num();

  // Store the model for each iteration.
  ModelStorage::GetInstance().StoreModelByIterNum(iter_num_);

  for (auto round : rounds_) {
    round->Reset();
  }

  iter_num_++;
  KernelContext::GetInstance().set_curr_iter_num(iter_num_);
  MS_LOG(INFO) << "Proceed to next iteration:" << iter_num_ << "\n";
}

std::vector<std::shared_ptr<Round>> &Iteration::rounds() { return rounds_; }
}  // namespace ps
}  // namespace mindspore
