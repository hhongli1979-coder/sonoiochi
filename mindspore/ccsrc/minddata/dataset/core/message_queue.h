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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_MESSAGE_QUEUE_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_MESSAGE_QUEUE_H_

#include <memory>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#include <stdio.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#include <signal.h>
#include <errno.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <stdlib.h>
#include <sys/shm.h>
#endif

#include "include/api/status.h"
#include "minddata/dataset/include/dataset/constants.h"
#include "minddata/dataset/core/data_type.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
class DATASET_API MessageQueue{
 public:
  MessageQueue(int msg_queue_id);

  ~MessageQueue();

  // the below is the message content
  long mtype;         // the message type, 777 indicate to master to worker, 999 indicate to worker to master

  int shm_id;         // the shm id

  uint64_t shm_size;  // the shm size

 private:
  int msg_queue_id_;  // the msg queue id
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_CORE_MESSAGE_QUEUE_H_
