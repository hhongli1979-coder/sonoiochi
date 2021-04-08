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

#include "ps/server/server.h"
#include <memory>
#include <string>
#include <csignal>
#include "mindarmour/cipher/cipher_mgr.h"
#include "ps/server/round.h"
#include "ps/server/communicator_base.h"
#include "ps/server/http_communicator.h"
#include "ps/server/tcp_communicator.h"
#include "ps/server/counter.h"
#include "ps/server/meta_storage.h"
#include "ps/server/model_storage.h"

namespace mindspore {
namespace ps {
static std::shared_ptr<CommunicatorBase> g_server_comm = nullptr;
void SignalHandler(int signal) {
  MS_LOG(INFO) << "Signal captured: " << signal;
  if (g_server_comm != nullptr) {
    g_server_comm->Stop();
  }
}

// Each step of the server pipeline may have dependency on other steps, which includes:

// LoadServerContext must be the first step to set contexts for later steps.

// Server Running relies on Route Register:
// StartCommunicator---->InitIteration

// Metadata Register relies on Hash Ring of Servers which relies on Network Building Completion:
// RegisterRoundKernel---->StartCommunicator

// Kernel Initialization relies on TrainEngine Initialization:
// RegisterRoundKernel---->InitTrainEngine

// Getting Model Size relies on ModelStorage Initialization which relies on TrainEngine Initialization:
// InitCipher---->InitTrainEngine
void Server::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  func_graph_ = func_graph;
  signal(SIGINT, SignalHandler);
  LoadServerContext();
  BuildNetwork();
  InitIteration();
  StartCommunicator();
  InitTrainEngine();
  InitCipher();
  RegisterRoundKernel();

  MS_LOG(INFO) << "Server started successfully.";
  // Wait internal and external communicator to stop.
  exter_comm_->CommunicatorBase::WaitUntilCommStop();
  inter_comm_->WaitUntilCommStop();
  MsException::Instance().CheckException();
  return;
}

void Server::LoadServerContext() {
  thread_pool_ = std::make_shared<ThreadPool>(32, 32);
  server_mode_ = PSContext::instance()->server_mode();
  worker_num_ = PSContext::instance()->worker_num();
  fl_server_port_ = PSContext::instance()->fl_server_port();
  start_fl_job_cnt_ = PSContext::instance()->start_fl_job_cnt();
  float percent_for_update_model_ = 0.7;
  float percent_for_get_model_ = 1;
  update_model_cnt_ = static_cast<size_t>(std::ceil(start_fl_job_cnt_ * percent_for_update_model_));
  get_model_cnt_ = static_cast<size_t>(std::ceil(update_model_cnt_ * percent_for_get_model_));
  cipher_client_num_need_ = PSContext::instance()->cipher_client_num();
  float share_client_ratio = PSContext::instance()->share_client_ratio();
  cipher_share_clients_num_need_ = size_t(cipher_client_num_need_ * share_client_ratio);
  cipher_reconstruct_clients_num_need_ = PSContext::instance()->cipher_t() + 1;

  MS_LOG(INFO) << "Initializing cipher cipher_client_num:" << cipher_client_num_need_
               << ", share_client_ratio:" << share_client_ratio;
  return;
}

void Server::BuildNetwork() {
  // Need to initialize TCP communicator for inner-cluster communication for every mode.
  // Inner-cluster communication is used for ensuring distributed consistency and AllReduce.
  inter_comm_ = std::make_shared<TcpCommunicator>(thread_pool_);
  MS_EXCEPTION_IF_NULL(inter_comm_);
  inter_comm_->Init();

  if (server_mode_ == kServerModeFL) {
    MS_LOG(INFO) << "This Server is in Federated Learning mode.";
    auto http_comm = std::make_shared<HttpCommunicator>(thread_pool_);
    MS_EXCEPTION_IF_NULL(http_comm);
    http_comm->Init("0.0.0.0", fl_server_port_);
    exter_comm_ = http_comm;
  } else if (server_mode_ == kServerModePS) {
    MS_LOG(INFO) << "This Server is in Parameter Server mode.";
    exter_comm_ = inter_comm_;
  } else {
    MS_LOG(EXCEPTION) << "Server does not support mode " << server_mode_;
  }
  g_server_comm = exter_comm_;
  return;
}

void Server::InitStorageRouter() {
  router_ = std::make_shared<ConsistentHashRing>(32);
  uint32_t rank_size = PSContext::instance()->initial_server_num();
  for (uint32_t i = 0; i < rank_size; i++) {
    bool ret = router_->Insert(i);
    if (!ret) {
      MS_LOG(EXCEPTION) << "Add node " << i << " to router of meta storage failed.";
      return;
    }
  }
}

void Server::InitIteration() {
  iteration_ = std::make_shared<Iteration>();
  MS_EXCEPTION_IF_NULL(iteration_);

  std::shared_ptr<Round> start_fl_job_round =
    std::make_shared<Round>("startFLJob", false, 3000, start_fl_job_cnt_, true);
  iteration_->AddRound(start_fl_job_round);

  std::shared_ptr<Round> update_model_round =
    std::make_shared<Round>("updateModel", false, 3000, update_model_cnt_, true);
  iteration_->AddRound(update_model_round);

  std::shared_ptr<Round> get_model_round = std::make_shared<Round>("getModel", false, 3000, get_model_cnt_, false);
  iteration_->AddRound(get_model_round);

  std::shared_ptr<Round> async_update_model_round = std::make_shared<Round>("asyncUpdateModel");
  iteration_->AddRound(async_update_model_round);

  std::shared_ptr<Round> async_get_model_round = std::make_shared<Round>("asyncGetModel");
  iteration_->AddRound(async_get_model_round);

  std::shared_ptr<Round> exchange_keys_round =
    std::make_shared<Round>("exchangeKeys", false, 3000, cipher_client_num_need_, true);
  iteration_->AddRound(exchange_keys_round);

  std::shared_ptr<Round> get_keys_round =
    std::make_shared<Round>("getKeys", false, 3000, cipher_client_num_need_, true);
  iteration_->AddRound(get_keys_round);

  std::shared_ptr<Round> share_secrets_round =
    std::make_shared<Round>("shareSecrets", false, 3000, cipher_share_clients_num_need_, true);
  iteration_->AddRound(share_secrets_round);
  std::shared_ptr<Round> get_secrets_round =
    std::make_shared<Round>("getSecrets", false, 3000, cipher_share_clients_num_need_, true);
  iteration_->AddRound(get_secrets_round);

  std::shared_ptr<Round> client_list_round =
    std::make_shared<Round>("getClientList", false, 3000, get_model_cnt_, true);
  iteration_->AddRound(client_list_round);

  std::shared_ptr<Round> reconstruct_secret_round =
    std::make_shared<Round>("reconstructSecrets", false, 3000, get_model_cnt_, true);
  iteration_->AddRound(reconstruct_secret_round);

  if (server_mode_ == kServerModePS) {
    std::shared_ptr<Round> ps_handle_push_round =
      std::make_shared<Round>("push", false, 3000, static_cast<size_t>(worker_num_));
    iteration_->AddRound(ps_handle_push_round);
    std::shared_ptr<Round> ps_handle_pull_round =
      std::make_shared<Round>("pull", false, 3000, static_cast<size_t>(worker_num_));
    iteration_->AddRound(ps_handle_pull_round);
  }

  MS_EXCEPTION_IF_NULL(exter_comm_);
  TimeOutCb time_out_cb = std::bind(&Iteration::Next, iteration_);
  FinishIterCb finish_iter_cb = std::bind(&Iteration::Next, iteration_);
  iteration_->InitRounds(exter_comm_, time_out_cb, finish_iter_cb);
  return;
}

void Server::InitCipher() {
  cipher_mgr_ = &mindarmour::CipherMgr::GetInstance();

  int cipher_t = PSContext::instance()->cipher_t();
  unsigned char cipher_p[SECRET_MAX_LEN] = {0};
  int cipher_g = 1;
  unsigned char cipher_prime[PRIME_MAX_LEN] = {0};
  float dp_eps = 10;
  float dp_delta = 0.01;
  float dp_norm_clip = 1.0;
  int encrypt_type = 0;

  mpz_t prim;
  mpz_init(prim);
  mindspore::mindarmour::GetRandomPrime(prim);
  mindspore::mindarmour::PrintBigInteger(prim, 16);
  // mpz_init_set_str(prim, "8736b6ae9f756616aada25ad8621bf2d45a69b325bd6732d279232f287e745ff", 16);

  size_t len_cipher_prime;
  mpz_export((unsigned char *)cipher_prime, &len_cipher_prime, sizeof(unsigned char), 1, 0, 0, prim);

  mindarmour::CipherPublicPara param;
  param.g = cipher_g;
  param.t = cipher_t;
  memcpy_s(param.p, SECRET_MAX_LEN, cipher_p, SECRET_MAX_LEN);
  memcpy_s(param.prime, PRIME_MAX_LEN, cipher_prime, PRIME_MAX_LEN);
  param.dp_delta = dp_delta;
  param.dp_eps = dp_eps;
  param.dp_norm_clip = dp_norm_clip;
  param.encrypt_type = encrypt_type;

  cipher_mgr_->Init(param, 10000000000, cipher_client_num_need_, cipher_share_clients_num_need_,
                    cipher_reconstruct_clients_num_need_);
}

void Server::InitTrainEngine() {
  size_t train_engine_required_cnt = 0;
  if (server_mode_ == kServerModeFL) {
    train_engine_required_cnt = update_model_cnt_;
  } else {
    train_engine_required_cnt = worker_num_;
  }
  // The train engine instance is used in both push-type and pull-type kernels,
  // so the required_cnt of these kernels must be the same as update_model_cnt_.
  MS_LOG(INFO) << "Required count for push-type and pull-type kernels is " << train_engine_required_cnt;
  auto train_engine = &TrainEngine::GetInstance();
  train_engine->Init(func_graph_, train_engine_required_cnt);
  ModelStorage::GetInstance().Init();
  return;
}

void Server::RegisterRoundKernel() {
  MS_EXCEPTION_IF_NULL(iteration_);
  auto rounds = iteration_->rounds();
  if (rounds.empty()) {
    MS_LOG(EXCEPTION) << "Server has no round registered.";
    return;
  }

  for (auto &round : rounds) {
    std::string name = round->name();
    std::shared_ptr<RoundKernel> round_kernel = RoundKernelFactory::GetInstance().Create(name);
    if (round_kernel == nullptr) {
      MS_LOG(EXCEPTION) << "Round kernel for round " << name << " is not registered.";
      return;
    }
    round_kernel->Init(round->required_cnt());
    round->RegistKernel(round_kernel);
  }
  return;
}

void Server::StartCommunicator() {
  MS_EXCEPTION_IF_NULL(inter_comm_);
  MS_EXCEPTION_IF_NULL(exter_comm_);

  // Must start communicators after message handlers are set.
  MS_LOG(INFO) << "Start internal communicator.";
  inter_comm_->Start();
  InitStorageRouter();
  MetaStorage::GetInstance().Init(inter_comm_, router_);
  CollHandler::GetInstance().Init(inter_comm_);
  Counter::GetInstance().Init(inter_comm_);

  MS_LOG(INFO) << "Start external communicator.";
  exter_comm_->Start();
}
}  // namespace ps
}  // namespace mindspore
