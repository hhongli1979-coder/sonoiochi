/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_SESSION_SESSION_CONTEXT_H
#define MINDSPORE_CCSRC_BACKEND_SESSION_SESSION_CONTEXT_H
#include <vector>
#include <map>
#include <functional>
#include <memory>
#include <utility>
#include <string>

#include "ir/tensor.h"
#include "pipeline/jit/resource_base.h"
#include "utils/ms_context.h"
#include "backend/session/runtime_api.h"
#include "backend/session/thread_pool.h"
#include <fstream>

namespace mindspore {
namespace session {
const char kInputCtrlTensors[] = "input_ctrl_tensors";

class Context : public pipeline::ResourceBase {
 public:
  explicit Context(std::string target = kAscendDevice, uint32_t device_id = 0)
      : target_(std::move(target)), device_id_(device_id), thread_pool_(nullptr){
    out_log.open("log.txt",std::ios::app);
  }
  ~Context(){ out_log.close(); };

  uint32_t device_id() const { return device_id_; }
  static std::shared_ptr<Context> GetInstance();
  void AddManager(const FuncGraphManagerPtr &m) { manager_list_.push_back(m); }
  ThreadPool* GetThreadPoolPtr(){ return thread_pool_;}
  size_t GetThreadCount(){ return thread_count_;}
  void InitThreadPool();
  void AddLog(std::string txt);

 private:
  std::vector<FuncGraphManagerPtr> manager_list_;
  std::string target_;
  uint32_t device_id_;
  ThreadPool* thread_pool_;
  size_t thread_count_ = 12;
  std::ofstream out_log;
};
}  // namespace session
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_SESSION_SESSION_CONTEXT_H
