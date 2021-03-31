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

#ifndef MINDSPORE_CCSRC_PS_WORKER_WORKER_H_
#define MINDSPORE_CCSRC_PS_WORKER_WORKER_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ps/common/common.h"
#include "proto/ps.pb.h"
#include "proto/comm.pb.h"
#include "ps/ps_context.h"
#include "ps/core/worker_node.h"
#include "ps/core/cluster_metadata.h"

namespace mindspore {
namespace ps {
typedef struct {
  struct timeval start_time;
  struct timeval end_time;
} TimeSpan;
class Uworker {
 public:
  static Uworker &GetInstance() {
    static Uworker instance;
    return instance;
  }
  void Run() {
    worker_num_ = PSContext::instance()->worker_num();
    server_num_ = PSContext::instance()->server_num();
    scheduler_ip_ = PSContext::instance()->scheduler_ip();
    scheduler_port_ = PSContext::instance()->scheduler_port();
    core::ClusterMetadata::instance()->Init(worker_num_, server_num_, scheduler_ip_, scheduler_port_);
    MS_LOG(INFO) << "Initialize cluster config for worker. Worker number:" << worker_num_
                 << ", Server number:" << server_num_ << ", Scheduler ip:" << scheduler_ip_
                 << ", Scheduler port:" << scheduler_port_;
    worker_node_ = std::make_shared<core::WorkerNode>();
    worker_node_->Start();
    return;
  }
  bool SendToServer(uint32_t server_rank, const std::string &message, uint32_t timeout = 3) {
    // return worker_node_->Send(NodeRole::SERVER, server_rank, message, timeout);
    return true;
  }
  bool SendToServerWithRsp(uint32_t server_rank, const std::string &message, std::string *rsp, uint32_t timeout = 3) {
    // return worker_node_->Send(NodeRole::SERVER, server_rank, message, rsp, timeout);
    return true;
  }
  void RecordStartTime(const std::string &name) {
    TimeSpan time_span;
    struct timeval start_time;
    gettimeofday(&start_time, nullptr);
    time_span.start_time = start_time;
    time_spans_[name].push_back(time_span);
  }
  void RecordEndTime(const std::string &name) {
    struct timeval end_time;
    gettimeofday(&end_time, nullptr);
    time_spans_[name][time_spans_[name].size() - 1].end_time = end_time;
  }
  void TryPrintTime(const std::string &name, size_t cnt) {
    if (time_spans_[name].size() == cnt) {
      size_t total_time = 0;
      for (auto span : time_spans_[name]) {
        auto start_time = span.start_time;
        auto end_time = span.end_time;
        const uint64_t u_sec = 1000000;
        size_t cost = u_sec * static_cast<uint64_t>(end_time.tv_sec - start_time.tv_sec);
        cost += static_cast<uint64_t>(end_time.tv_usec - start_time.tv_usec);
        total_time += cost;
      }
      MS_LOG(INFO) << "Total time for " << name << " is " << total_time;
      time_spans_[name].clear();
    }
    return;
  }

 private:
  Uworker() = default;
  ~Uworker() = default;
  Uworker(const Uworker &) = delete;
  Uworker &operator=(const Uworker &) = delete;

  uint32_t server_num_;
  uint32_t worker_num_;
  std::string scheduler_ip_;
  uint16_t scheduler_port_;
  std::shared_ptr<core::WorkerNode> worker_node_;

  std::map<std::string, std::vector<TimeSpan>> time_spans_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_WORKER_WORKER_H_
