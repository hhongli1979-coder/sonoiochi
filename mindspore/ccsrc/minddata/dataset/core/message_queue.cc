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
#include "minddata/dataset/core/message_queue.h"

#include <string>

#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/core/type_id.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
MessageQueue::MessageQueue(int msg_queue_id) : msg_queue_id_(msg_queue_id) {}

MessageQueue::~MessageQueue() { 
  if (msg_queue_id_ != -1) {
    if (msgctl(msg_queue_id_, IPC_RMID, 0) == -1) {
      MS_LOG(ERROR) << "Delete msg queue id: " << msg_queue_id_ << " failed.";
    }
  }
}
}  // namespace dataset
}  // namespace mindspore
