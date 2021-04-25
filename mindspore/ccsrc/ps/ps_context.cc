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

#include "ps/ps_context.h"
#include "utils/log_adapter.h"
#include "utils/ms_utils.h"
#include "backend/kernel_compiler/kernel.h"
#include "ps/ps_cache/ps_cache_manager.h"
#include "ps/ps_cache/ps_data/ps_data_prefetch.h"

namespace mindspore {
namespace ps {
std::shared_ptr<PSContext> PSContext::instance() {
  static std::shared_ptr<PSContext> ps_instance = nullptr;
  if (ps_instance == nullptr) {
    ps_instance.reset(new (std::nothrow) PSContext());
  }
  return ps_instance;
}

void PSContext::SetPSEnable(bool enabled) {
  ps_enabled_ = enabled;
  if (!ps_enabled_) {
    MS_LOG(INFO) << "PS mode is disabled.";
  }
}

bool PSContext::is_ps_enabled() const { return ps_enabled_; }

void PSContext::Reset() {
  ps_enabled_ = false;
  is_worker_ = false;
  is_pserver_ = false;
  is_sched_ = false;
  if (ps::PsDataPrefetch::GetInstance().cache_enable()) {
    ps_cache_instance.Finalize();
    set_cache_enable(false);
  }
}

bool PSContext::is_worker() const { return ps_enabled_ && role_ == kEnvRoleOfWorker; }

bool PSContext::is_server() const { return ps_enabled_ && role_ == kEnvRoleOfServer; }

bool PSContext::is_scheduler() const { return ps_enabled_ && role_ == kEnvRoleOfScheduler; }

uint32_t PSContext::initial_worker_num() { return worker_num_; }

uint32_t PSContext::initial_server_num() { return server_num_; }

std::string PSContext::scheduler_host() { return scheduler_host_; }

uint16_t PSContext::scheduler_port() { return scheduler_port_; }

void PSContext::SetPSRankId(int rank_id) { rank_id_ = rank_id; }

int PSContext::ps_rank_id() const { return rank_id_; }

void PSContext::InsertHashTableSize(const std::string &param_name, size_t cache_vocab_size, size_t embedding_size,
                                    size_t vocab_size) const {
  ps_cache_instance.InsertHashTableSize(param_name, cache_vocab_size, embedding_size, vocab_size);
}

void PSContext::ReInsertHashTableSize(const std::string &new_param_name, const std::string &cur_param_name,
                                      size_t cache_vocab_size, size_t embedding_size) const {
  ps_cache_instance.ReInsertHashTableSize(new_param_name, cur_param_name, cache_vocab_size, embedding_size);
}

void PSContext::InsertWeightInitInfo(const std::string &param_name, size_t global_seed, size_t op_seed) const {
  ps_cache_instance.InsertWeightInitInfo(param_name, global_seed, op_seed);
}

void PSContext::InsertAccumuInitInfo(const std::string &param_name, float init_val) const {
  ps_cache_instance.InsertAccumuInitInfo(param_name, init_val);
}

void PSContext::CloneHashTable(const std::string &dest_param_name, const std::string &src_param_name) const {
  ps_cache_instance.CloneHashTable(dest_param_name, src_param_name);
}

void PSContext::set_cache_enable(bool cache_enable) const {
  PsDataPrefetch::GetInstance().set_cache_enable(cache_enable);
}

void PSContext::set_rank_id(int rank_id) const { ps_cache_instance.set_rank_id(rank_id); }

bool PSContext::ps_ssl_enabled() const { return is_ps_ssl_enabled_; }

void PSContext::set_ps_ssl_enabled(bool enabled) { is_ps_ssl_enabled_ = enabled; }
}  // namespace ps
}  // namespace mindspore
