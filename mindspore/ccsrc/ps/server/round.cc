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

#include "ps/server/round.h"
#include <memory>
#include <string>
#include "ps/server/counter.h"

namespace mindspore {
namespace ps {
Round::Round(const std::string &name, bool check_timeout, size_t timeout_duration, size_t required_cnt, bool check_cnt)
    : name_(name),
      check_timeout_(check_timeout),
      timeout_duration_(timeout_duration),
      required_cnt_(required_cnt),
      check_cnt_(check_cnt) {}

void Round::Init(std::shared_ptr<core::CommunicatorBase> comm, TimeOutCb timeout_cb, FinishIterCb finish_iter_cb) {
  MS_EXCEPTION_IF_NULL(comm);
  comm_ = comm;
  comm_->RegisterMsgCallBack(name_, [&](std::shared_ptr<core::MessageHandler> msg) { Run(msg); });

  if (check_timeout_) {
    iter_timer_ = std::make_shared<IterationTimer>();
    iter_timer_->SetTimeOutCallBack([this, timeout_cb](void) -> void {
      MS_LOG(INFO) << "Round " << name_ << " timeout! Proceed to next iteration.";
      timeout_cb();
    });
    stop_timer_cb_ = [&](void) -> void {
      MS_LOG(INFO) << "Round " << name_ << " kernel stops its timer.";
      iter_timer_->Stop();
    };
  }

  finish_iter_cb_ = [this, finish_iter_cb](void) -> void {
    MS_LOG(INFO) << "Round " << name_ << " finished! Proceed to next iteration.";
    finish_iter_cb();
  };
  finalize_cb_ = [this](void) -> void { comm_->Stop(); };

  if (check_cnt_) {
    auto first_cnt_handler = std::bind(&Round::OnFirstCnt, this, std::placeholders::_1);
    auto last_cnt_handler = std::bind(&Round::OnEnoughCnt, this, std::placeholders::_1);
    Counter::GetInstance().RegisterCounter(name_, required_cnt_, {first_cnt_handler, last_cnt_handler});
  }
}

void Round::RegistKernel(std::shared_ptr<RoundKernel> kernel) {
  kernel_ = kernel;
  kernel_->set_stop_timer_cb(stop_timer_cb_);
  kernel_->set_finish_iter_cb(finish_iter_cb_);
  kernel_->set_finalize_cb(finalize_cb_);
  return;
}

void Round::Run(std::shared_ptr<core::MessageHandler> msg) {
  AddressPtr input = std::make_shared<Address>();
  input->addr = msg->data();
  input->size = msg->len();
  AddressPtr output = std::make_shared<Address>();
  bool ret = kernel_->Launch({input}, {}, {output});
  if (!ret) {
    MS_LOG(WARNING) << "Running round kernel of round " << name_ << " failed.";
  }
  comm_->SendResponse(output->addr, output->size, msg);
  kernel_->Release(output);
  return;
}

void Round::Reset() { kernel_->Reset(); }

std::string &Round::name() { return name_; }

size_t Round::required_cnt() { return required_cnt_; }

size_t Round::timeout_duration() { return timeout_duration_; }

void Round::OnFirstCnt(std::shared_ptr<core::MessageHandler>) {
  MS_LOG(INFO) << "Round " << name_ << " first count.";
  if (check_timeout_) {
    iter_timer_->Start(std::chrono::milliseconds(timeout_duration_));
  }
  return;
}

void Round::OnEnoughCnt(std::shared_ptr<core::MessageHandler> msg) {
  MS_LOG(INFO) << "Round " << name_ << " count is enough.";
  if (check_timeout_) {
    iter_timer_->Stop();
  }
  kernel_->OnLastCnt(msg);
  return;
}
}  // namespace ps
}  // namespace mindspore
