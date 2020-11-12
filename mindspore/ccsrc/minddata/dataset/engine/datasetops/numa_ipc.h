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
#include "minddata/dataset/util/status.h"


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

Status select_numa_node(int32_t *numa_node_id) {
  int32_t shm_id, sem_id;
  int32_t bind_sum = 0;

  // Temp get rank_id and rank_num with cobnfig setting way
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  int32_t rank_id = cfg->rank_id();
  int32_t rank_num = cfg->rank_num();

  // sort the numa node free memory
  std::vector<std::pair<int32_t, int64_t>> free_mem;
  for (int32_t i=0; i <= numa_max_node(); ++i) {
    int64_t free_avail;
    int64_t total_mem = numa_node_size(i, &free_avail);
    free_mem.emplace_back(std::make_pair(i, free_avail));
    MS_LOG(DEBUG) << "numa node id: " << i << ", total_mem(B): " << total_mem << "free_mem(B):" << free_avail;
  }
  std::sort(free_mem.begin(), free_mem.end(),compare_func);

  // using share memory to query numa node binding time
  numa_setting *p_setting;
  shm_id = shmget(IPCKEY, 1024, 0640 | IPC_CREAT);
  if (shm_id == -1) {
    MS_LOG(WARNING) << "Create shared memory failed";
  }

  sem_id = sem_create(IPCKEY);
  p(sem_id);
  p_setting = (numa_setting *)shmat(shm_id, NULL, 0);

  auto num_numa_nodes = numa_max_node() + 1;
  *numa_node_id = static_cast<unsigned int>(rank_id % num_numa_nodes);


  // temp fix shape array bind[16]
  for (int i=0; i < 16; i++) {
    bind_sum += p_setting->bind[i];
  }
  for (int i=0; i<free_mem.size(); i++) {
    MS_LOG(WARNING) << "numa_id： " << free_mem[i].first << ", free_memory(B): " << free_mem[i].second;
    if (p_setting->bind[i] >= std::ceil(rank_num / num_numa_nodes))  continue;
    *numa_node_id = i;
  }

  p_setting->bind[*numa_node_id]++;
  v(sem_id);
  MS_LOG(WARNING) << "Device queue, binding thread to numa node:" << *numa_node_id;

  // release shared memory and semaphore
  if (bind_sum == rank_num) {
    union semun sem;
    sem.val = 0;
    semctl(sem_id, 0, IPC_RMID, sem);
    if (shmctl(shm_id, IPC_RMID, NULL)== -1) {
      MS_LOG(ERROR) << "==== Remove semaphore and shared memory failed ====";
    }
    MS_LOG(WARNING) << "==== Remove semaphore and shared memory====";
  }

  int32_t systemRet = system("ipcs -m");
  if (systemRet == -1) { MS_LOG(WARNING) << "Execute command ipcs failed";}

  return Status::OK;
}