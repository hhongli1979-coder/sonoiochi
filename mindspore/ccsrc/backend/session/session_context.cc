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
#include "backend/session/session_context.h"

namespace mindspore {
namespace session {
ThreadPool *CreateLiteThreadPool(int thread_num, int mode) { return CreateThreadPool(thread_num, mode); }
std::shared_ptr<Context> Context::GetInstance() {
  static std::shared_ptr<Context> context_singleton = std::make_shared<Context>();
  if(context_singleton->GetThreadPoolPtr() == nullptr) {
    context_singleton->InitThreadPool();
  }
  return context_singleton;
}

void Context::InitThreadPool() {
  if(thread_pool_ == nullptr) {
    std::ifstream fin("./set_thread_num.txt");
    if (fin.good()) {
      fin >> thread_count_;
    }
    MS_LOG(INFO)<<"thread_count_:"<<thread_count_;
    thread_pool_ = CreateLiteThreadPool(thread_count_, 1);
    MS_LOG(INFO)<<"thread_count_:"<<thread_count_;
  }
}
}  // namespace session
}  // namespace mindspore
