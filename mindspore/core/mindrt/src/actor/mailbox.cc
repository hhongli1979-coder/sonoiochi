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
#include "actor/mailbox.h"

namespace mindspore {
std::atomic<size_t> enqueue_cnt = 0;
std::atomic<size_t> enqueue_cnt2 = 0;
std::atomic<size_t> get_cnt1 = 0;
std::atomic<size_t> get_cnt2 = 0;
int print_gap = 10;
thread_local std::mutex only_lock;

uint64_t GetMailTime() {
  auto now = std::chrono::system_clock::now();
  int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
  return static_cast<uint64_t>(ns);
}

int BlockingMailBox::EnqueueMessage(std::unique_ptr<mindspore::MessageBase> msg) {
  {
    // std::unique_lock<std::mutex> ulk(lock);
    auto start_tmp_lock = GetMailTime();
    only_lock.lock();
    auto end_tmp_lock = GetMailTime();
    only_lock.unlock();
    auto start = GetMailTime();
    lock.lock();
    auto end = GetMailTime();
    (void)enqueMailBox->emplace_back(std::move(msg));
    lock.unlock();
    if (end - start > 1000000) {
      enqueue_cnt++;
      if (enqueue_cnt % print_gap == 0)
        MS_LOG(WARNING) << "EnqueueMessage: cnt " << enqueue_cnt << ", current time: " << end - start << " ns."
                        << ", start: " << start << ", end: " << end;
    }
    if (end_tmp_lock - start_tmp_lock > 1000000) {
      enqueue_cnt2++;
      if (enqueue_cnt2 % print_gap == 0)
        MS_LOG(WARNING) << "EnqueueMessage: cnt " << enqueue_cnt2 << ", current time: " << end_tmp_lock - start_tmp_lock
                        << " ns."
                        << ", start: " << start_tmp_lock << ", end: " << end_tmp_lock;
    }
  }

  cond.notify_all();
  return 0;
}

std::list<std::unique_ptr<MessageBase>> *BlockingMailBox::GetMsgs() {
  std::list<std::unique_ptr<MessageBase>> *ret;
  {
    uint64_t end1 = 0;
    uint64_t start2 = 0;
    auto start1 = GetMailTime();
    std::unique_lock<std::mutex> ulk(lock);
    // while (enqueMailBox->empty()) {
    end1 = GetMailTime();

    cond.wait(ulk, [this] { return !this->enqueMailBox->empty(); });
    start2 = GetMailTime();
    // }
    enqueMailBox->swap(*dequeMailBox);
    ret = dequeMailBox;
    auto end2 = GetMailTime();
    if (end1 - start1 > 1000000) {
      get_cnt1++;
      if (get_cnt1 % print_gap == 0)
        MS_LOG(WARNING) << "GetMsgs: cnt1 " << get_cnt1 << ", current time: " << end1 - start1 << " ns."
                        << ", start: " << start1 << ", end: " << end1;
    }
    if (end2 - start2 > 1000000) {
      get_cnt2++;
      if (get_cnt2 % print_gap == 0)
        MS_LOG(WARNING) << "GetMsgs: cnt2 " << get_cnt2 << ", current time: " << end2 - start2 << " ns."
                        << ", start: " << start2 << ", end: " << end2;
    }
  }
  return ret;
}

int NonblockingMailBox::EnqueueMessage(std::unique_ptr<mindspore::MessageBase> msg) {
  bool empty = false;
  bool released = false;
  {
    std::unique_lock<std::mutex> ulk(lock);
    empty = enqueMailBox->empty();
    (void)enqueMailBox->emplace_back(std::move(msg));
    released = this->released_;
  }
  if (empty && released && notifyHook) {
    (*notifyHook.get())();
  }
  return 0;
}

std::list<std::unique_ptr<MessageBase>> *NonblockingMailBox::GetMsgs() {
  std::list<std::unique_ptr<MessageBase>> *ret;
  {
    std::unique_lock<std::mutex> ulk(lock);
    if (enqueMailBox->empty()) {
      released_ = true;
      return nullptr;
    }
    dequeMailBox->swap(*enqueMailBox);
    ret = dequeMailBox;
    released_ = false;
  }

  return ret;
}

int HQueMailBox::EnqueueMessage(std::unique_ptr<mindspore::MessageBase> msg) {
  bool empty = mailbox.Empty();
  MessageBase *msgPtr = msg.release();
  while (!mailbox.Enqueue(msgPtr)) {
  }
  if (empty && notifyHook) {
    (*notifyHook.get())();
  }
  return 0;
}

std::unique_ptr<MessageBase> HQueMailBox::GetMsg() {
  std::unique_ptr<MessageBase> msg(mailbox.Dequeue());
  return msg;
}
}  // namespace mindspore
