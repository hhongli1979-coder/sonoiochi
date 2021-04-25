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

#ifndef MINDSPORE_CCSRC_PS_CONTEXT_H_
#define MINDSPORE_CCSRC_PS_CONTEXT_H_

#include <string>
#include <memory>
#include "utils/log_adapter.h"
#include "ps/constants.h"
#include "ps/core/cluster_metadata.h"

namespace mindspore {
namespace ps {
constexpr char kServerModePS[] = "PARAMETER_SERVER";
constexpr char kServerModeFL[] = "FEDERATED_LEARNING";
constexpr char kEnvRole[] = "MS_ROLE";
constexpr char kEnvRoleOfPServer[] = "MS_PSERVER";
constexpr char kEnvRoleOfWorker[] = "MS_WORKER";
constexpr char kEnvRoleOfScheduler[] = "MS_SCHED";
constexpr char kEnvRoleOfServer[] = "MS_SERVER";
constexpr char kEnvRoleOfNotPS[] = "MS_NOT_PS";
constexpr char kNotEncryptType[] = "NotEncrypt";
constexpr char kPWEncryptType[] = "PWEncrypt";
constexpr char kDPEncryptType[] = "DPEncrypt";

class PSContext {
 public:
  ~PSContext() = default;
  PSContext(PSContext const &) = delete;
  PSContext &operator=(const PSContext &) = delete;
  static std::shared_ptr<PSContext> instance();

  void SetPSEnable(bool enabled);
  bool is_ps_enabled() const;
  void Reset();
  bool is_worker() const;
  bool is_server() const;
  bool is_scheduler() const;
  uint32_t initial_worker_num();
  uint32_t initial_server_num();
  std::string scheduler_host();
  uint16_t scheduler_port();
  void SetPSRankId(int rank_id);
  int ps_rank_id() const;
  void InsertHashTableSize(const std::string &param_name, size_t cache_vocab_size, size_t embedding_size,
                           size_t vocab_size) const;
  void ReInsertHashTableSize(const std::string &new_param_name, const std::string &cur_param_name,
                             size_t cache_vocab_size, size_t embedding_size) const;
  void InsertWeightInitInfo(const std::string &param_name, size_t global_seed, size_t op_seed) const;
  void InsertAccumuInitInfo(const std::string &param_name, float init_val) const;
  void CloneHashTable(const std::string &dest_param_name, const std::string &src_param_name) const;
  void set_cache_enable(bool cache_enable) const;
  void set_rank_id(int rank_id) const;
  bool ps_ssl_enabled() const;
  void set_ps_ssl_enabled(bool enabled);

  void set_server_mode(const std::string &server_mode) {
    if (server_mode != kServerModePS && server_mode != kServerModeFL) {
      MS_LOG(EXCEPTION) << server_mode << " is invalid. Server mode must be " << kServerModePS << " or "
                        << kServerModeFL;
      return;
    }
    server_mode_ = server_mode;
  }
  std::string server_mode() const { return server_mode_; }
  void set_encrypt_type(const std::string &encrypt_type) {
    if (encrypt_type != kNotEncryptType && encrypt_type != kDPEncryptType && encrypt_type != kPWEncryptType) {
      MS_LOG(EXCEPTION) << encrypt_type << " is invalid. Encrypt type must be " << kNotEncryptType << " or "
                        << kDPEncryptType << " or " << kPWEncryptType;
      return;
    }
    encrypt_type_ = encrypt_type;
  }
  std::string encrypt_type() const { return encrypt_type_; }
  void set_ms_role(const std::string &role) {
    if (!ps_enabled_) {
      MS_LOG(WARNING) << "ps_context is not enabled. Role is not set:" << role;
      return;
    }
    if (role != kEnvRoleOfWorker && role != kEnvRoleOfScheduler && role != kEnvRoleOfServer) {
      MS_LOG(EXCEPTION) << "ms_role " << role << " is invalid.";
      return;
    }
    role_ = role;
  }
  std::string ms_role() const { return role_; }
  void set_worker_num(uint32_t worker_num) { worker_num_ = worker_num; }
  uint32_t worker_num() const { return worker_num_; }
  void set_server_num(uint32_t server_num) {
    if (server_num == 0) {
      MS_LOG(EXCEPTION) << "Server number must be greater than 0.";
      return;
    }
    server_num_ = server_num;
  }
  uint32_t server_num() const { return server_num_; }
  void set_scheduler_ip(const std::string &sched_ip) { scheduler_host_ = sched_ip; }
  std::string scheduler_ip() const { return scheduler_host_; }
  void set_scheduler_port(uint16_t sched_port) { scheduler_port_ = sched_port; }
  uint16_t scheduler_port() const { return scheduler_port_; }
  void set_fl_server_port(uint16_t fl_server_port) { fl_server_port_ = fl_server_port; }
  uint16_t fl_server_port() const { return fl_server_port_; }
  void set_fl_client_enable(bool enabled) { fl_client_enable_ = enabled; }
  bool fl_client_enable() { return fl_client_enable_; }
  void set_fl_secure_enable(bool enabled) { fl_secure_enable_ = enabled; }
  bool fl_secure_enable() { return fl_secure_enable_; }
  void set_start_fl_job_cnt(size_t start_fl_job_cnt) { start_fl_job_cnt_ = start_fl_job_cnt; }
  size_t start_fl_job_cnt() const { return start_fl_job_cnt_; }
  void set_fl_name(const std::string &fl_name) { fl_name_ = fl_name; }
  std::string fl_name() const { return fl_name_; }
  void set_iteration_num(size_t iteration_num) { iteration_num_ = iteration_num; }
  size_t iteration_num() const { return iteration_num_; }
  void set_epoch_num(size_t epoch_num) { epoch_num_ = epoch_num; }
  size_t epoch_num() const { return epoch_num_; }
  void set_batch_size(size_t batch_size) { batch_size_ = batch_size; }
  size_t batch_size() const { return batch_size_; }
  void set_cipher_t(int cipher_t) { cipher_t_ = cipher_t; }
  int cipher_t() { return cipher_t_; }
  void set_cipher_client_num(int cipher_client_num) { cipher_client_num_ = cipher_client_num; }
  int cipher_client_num() { return cipher_client_num_; }
  void set_share_client_ratio(float share_client_ratio) { share_client_ratio_ = share_client_ratio; }
  float share_client_ratio() { return share_client_ratio_; }

  void set_dp_eps(float dp_eps) { dp_eps_ = dp_eps; }
  float dp_eps() { return dp_eps_; }
  void set_dp_delta(float dp_delta) { dp_delta_ = dp_delta; }
  float dp_delta() { return dp_delta_; }
  void set_dp_norm_clip(float dp_norm_clip) { dp_norm_clip_ = dp_norm_clip; }
  float dp_norm_clip() { return dp_norm_clip_; }

  void set_use_async_fed_avg(bool use_async_fed_avg) { use_async_fed_avg_ = use_async_fed_avg; }
  bool use_async_fed_avg() { return use_async_fed_avg_; }
  void set_async_fed_avg_alpha(float alpha) { async_fed_avg_alpha_ = alpha; }
  float async_fed_avg_alpha() { return async_fed_avg_alpha_; }

 private:
  PSContext()
      : ps_enabled_(false),
        is_worker_(false),
        is_pserver_(false),
        is_sched_(false),
        is_ps_ssl_enabled_(false),
        rank_id_(-1),
        worker_num_(0),
        server_num_(0),
        scheduler_host_(""),
        scheduler_port_(0),
        server_mode_(kServerModePS),
        role_(kEnvRoleOfServer),
        fl_server_port_(0),
        fl_client_enable_(false),
        fl_secure_enable_(false),
        start_fl_job_cnt_(1),
        fl_name_(""),
        iteration_num_(0),
        epoch_num_(0),
        batch_size_(0),
        cipher_t_(0),
        cipher_client_num_(0),
        share_client_ratio_(0),

        dp_eps_(50),
        dp_delta_(0.01),
        dp_norm_clip_(1.0),
        encrypt_type_(kNotEncryptType),

        use_async_fed_avg_(false),
        async_fed_avg_alpha_(1.0) {}
  bool ps_enabled_;
  bool is_worker_;
  bool is_pserver_;
  bool is_server_;
  bool is_sched_;
  bool is_ps_ssl_enabled_;
  int rank_id_;
  uint32_t worker_num_;
  uint32_t server_num_;
  std::string scheduler_host_;
  uint16_t scheduler_port_;

  std::string server_mode_;
  std::string role_;
  uint16_t fl_server_port_;
  bool fl_client_enable_;
  bool fl_secure_enable_;
  size_t start_fl_job_cnt_;
  std::string fl_name_;
  size_t iteration_num_;
  size_t epoch_num_;
  size_t batch_size_;
  int cipher_t_;
  int cipher_client_num_;
  float share_client_ratio_;
  float dp_eps_;
  float dp_delta_;
  float dp_norm_clip_;
  std::string encrypt_type_;
  bool use_async_fed_avg_;
  float async_fed_avg_alpha_;
};
}  // namespace ps
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PS_CONTEXT_H_
