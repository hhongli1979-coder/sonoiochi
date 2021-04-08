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
#include "ps/server/communicator_base.h"
#include "ps/server/http_communicator.h"
#include "ps/server/tcp_communicator.h"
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
  Server() : train_engine_(nullptr), exter_comm_(nullptr), inter_comm_(nullptr) {}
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

  mindarmour::CipherMgr *cipher_mgr_;
  TrainEngine *train_engine_;
  FuncGraphPtr func_graph_;
  std::shared_ptr<ConsistentHashRing> router_;
  std::shared_ptr<ThreadPool> thread_pool_;
  std::shared_ptr<CommunicatorBase> exter_comm_;
  std::shared_ptr<TcpCommunicator> inter_comm_;
  std::shared_ptr<Iteration> iteration_;
  std::string server_mode_;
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
