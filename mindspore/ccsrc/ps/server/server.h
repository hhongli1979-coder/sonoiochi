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

#ifndef MINDSPORE_CCSRC_PS_SERVER_SERVER_H_
#define MINDSPORE_CCSRC_PS_SERVER_SERVER_H_

#include <memory>
#include <string>
#include "mindarmour/cipher/cipher_mgr.h"
#include "ps/common/common.h"
#include "ps/server/train_engine.h"
#include "ps/core/communicator/communicator_base.h"
#include "ps/core/communicator/tcp_communicator.h"
#include "ps/server/iteration.h"
#include "ps/server/round.h"
#include "ps/server/kernel/round/round_kernel_factory.h"
#include "ps/server/collective_handler.h"
#include "ps/server/consistent_hash_ring.h"

namespace mindspore {
namespace ps {
class Server {
 public:
  static Server &GetInstance() {
    static Server instance;
    return instance;
  }
  void Run(const FuncGraphPtr &func_graph);

 private:
  Server() : server_node_(nullptr), train_engine_(nullptr) {}
  ~Server() = default;
  Server(const Server &) = delete;
  Server &operator=(const Server &) = delete;

  void LoadServerContext();
  void BuildNetwork();
  void InitIteration();
  void InitCipher();
  void InitTrainEngine();
  void RegisterRoundKernel();
  void StartCommunicator();
  void InitStorageRouter();
  bool InitCrossServerCommunicator() {
    MS_EXCEPTION_IF_NULL(server_node_);
    MS_EXCEPTION_IF_NULL(task_executor_);

    cross_server_comm_ =
      server_node_->GetOrCreateTcpComm(scheduler_ip_, scheduler_port_, worker_num_, server_num_, task_executor_);
    MS_EXCEPTION_IF_NULL(cross_server_comm_);
    auto tcp_comm = std::dynamic_pointer_cast<core::TcpCommunicator>(cross_server_comm_);
    MS_EXCEPTION_IF_NULL(tcp_comm);
    tcp_comm->RegisterEventCallback(core::CLUSTER_TIMEOUT, [&]() {
      MS_LOG(ERROR) << "Event CLUSTER_TIMEOUT is captured. This is because some nodes(Scheduler/Server/Worker) are not "
                       "started during network building phase.";
      cross_server_comm_->Stop();
    });
    tcp_comm->RegisterEventCallback(core::SCHEDULER_TIMEOUT, [&]() {
      MS_LOG(ERROR) << "Event SCHEDULER_TIMEOUT is captured. This is because scheduler node is finalized or crashed.";
      cross_server_comm_->Stop();
    });
    tcp_comm->RegisterEventCallback(core::NODE_TIMEOUT, [&]() {
      MS_LOG(ERROR)
        << "Event NODE_TIMEOUT is captured. This is because some server nodes are finalized or crashed after the "
           "network building phase.";
      cross_server_comm_->Stop();
    });
    return true;
  }

  bool InitWorkerServerCommunicator() {
    MS_EXCEPTION_IF_NULL(server_node_);
    MS_EXCEPTION_IF_NULL(task_executor_);

    if (server_mode_ == kServerModeFL) {
      MS_LOG(INFO) << "This Server is in Federated Learning mode.";
      worker_server_comm_ = server_node_->GetOrCreateHttpComm("0.0.0.0", fl_server_port_, task_executor_);
      MS_EXCEPTION_IF_NULL(worker_server_comm_);
    } else if (server_mode_ == kServerModePS) {
      MS_LOG(INFO) << "This Server is in Parameter Server mode.";
      worker_server_comm_ = cross_server_comm_;
    } else {
      MS_LOG(EXCEPTION) << "Server does not support mode " << server_mode_;
    }
    return true;
  }

  std::shared_ptr<core::ServerNode> server_node_;
  mindarmour::CipherMgr *cipher_mgr_;
  TrainEngine *train_engine_;
  FuncGraphPtr func_graph_;
  std::shared_ptr<ConsistentHashRing> router_;
  std::shared_ptr<core::TaskExecutor> task_executor_;
  std::shared_ptr<core::CommunicatorBase> cross_server_comm_;
  std::shared_ptr<core::CommunicatorBase> worker_server_comm_;
  std::shared_ptr<Iteration> iteration_;
  std::string server_mode_;
  std::string scheduler_ip_;
  uint16_t scheduler_port_;
  uint32_t server_num_;
  uint32_t worker_num_;
  uint16_t fl_server_port_;
  size_t start_fl_job_cnt_;
  size_t update_model_cnt_;
  size_t get_model_cnt_;
  size_t cipher_client_num_need_;
  size_t cipher_share_clients_num_need_;
  size_t cipher_reconstruct_clients_num_need_;

  float percent_for_update_model_;
  float percent_for_get_model_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_SERVER_H_
