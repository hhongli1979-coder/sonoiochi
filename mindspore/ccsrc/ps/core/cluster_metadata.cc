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

#include "ps/core/cluster_metadata.h"
#include <string>

namespace mindspore {
namespace ps {
namespace core {
std::shared_ptr<ClusterMetadata> ClusterMetadata::instance() {
  static std::shared_ptr<ClusterMetadata> metadata_instance = nullptr;
  if (metadata_instance == nullptr) {
    metadata_instance.reset(new (std::nothrow) ClusterMetadata());
  }
  return metadata_instance;
}

void ClusterMetadata::Init(const uint32_t &worker_num, const uint32_t &server_num) {
  worker_num_ = worker_num;
  server_num_ = server_num;
}

uint32_t ClusterMetadata::total_worker_num() { return worker_num_; }

uint32_t ClusterMetadata::total_server_num() { return server_num_; }

void ClusterMetadata::set_total_worker_num(const uint32_t &worker_num) { worker_num_ = worker_num; }

void ClusterMetadata::set_total_server_num(const uint32_t &server_num) { server_num_ = server_num; }
}  // namespace core
}  // namespace ps
}  // namespace mindspore
