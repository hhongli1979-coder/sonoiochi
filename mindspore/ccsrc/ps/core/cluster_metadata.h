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

#ifndef MINDSPORE_CCSRC_PS_CORE_CLUSTER_METADATA_H_
#define MINDSPORE_CCSRC_PS_CORE_CLUSTER_METADATA_H_

#include <string>
#include <iostream>
#include <memory>
#include <utility>

#include "utils/log_adapter.h"

namespace mindspore {
namespace ps {
namespace core {
class ClusterMetadata {
 public:
  ~ClusterMetadata() = default;
  ClusterMetadata(ClusterMetadata const &) = delete;
  ClusterMetadata &operator=(const ClusterMetadata &) = delete;
  static std::shared_ptr<ClusterMetadata> instance();

  void Init(const uint32_t &worker_num, const uint32_t &server_num);
  uint32_t total_worker_num();
  uint32_t total_server_num();
  void set_total_worker_num(const uint32_t &worker_num);
  void set_total_server_num(const uint32_t &server_num);

 private:
  ClusterMetadata() : worker_num_(0), server_num_(0) {}
  uint32_t worker_num_;
  uint32_t server_num_;
};
}  // namespace core
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_CORE_CLUSTER_METADATA_H_
