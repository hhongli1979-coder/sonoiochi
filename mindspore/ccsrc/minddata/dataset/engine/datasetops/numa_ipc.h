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

#include <stdio.h>
#include <stdlib.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <string.h>
#include <sys/sem.h>
#include "utils/log_adapter.h"


// struct for storing numa binding info
typedef struct numa_setting {
  int32_t bind[16] = {0};
}numa_setting;

// union for storing semaphore info
union semun {
  int val;
  struct semid_ds *buf;
  unsigned short *array;
}arg;

// P operation will make semaphore value minus 1
int p(int sem_id) {
  struct sembuf sops = {0, -1, IPC_NOWAIT};
  return (semop(sem_id, &sops, 1));
}

// V operation will make semaphore value plus 1
int v(int sem_id) {
  struct sembuf sops = {0, +1, IPC_NOWAIT};
  return (semop(sem_id, &sops, 1));
}

int sem_create(key_t key) {
  int sem_id;
  union semun sem;
  sem.val = 0;

  // 1. Create semaphore for locking when writing the share memory
  sem_id = semget(key, 1, 0644 | IPC_CREAT | IPC_EXCL);
  if (sem_id == -1) {
    MS_LOG(WARNING) << "semaphore may already exist";
    sem_id = semget(key, 1, 0644);
    if (sem_id == -1) {
      MS_LOG(WARNING) << "semaphore get failed";
      return -1;
    }
  } else {
      // 2. init value of semaphore
      if (semctl(sem_id, 0, SETVAL, sem) == -1) {
        MS_LOG(WARNING) << "semaphore init set value failed";
      }
  }
  return sem_id;
}

bool compare_func(std::pair<int32_t, int64_t> a, std::pair<int32_t, int64_t> b) {
  return a.second > b.second;
}
