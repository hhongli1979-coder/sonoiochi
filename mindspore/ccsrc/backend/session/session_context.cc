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
#include <cstdlib>
#include <string>
#include <iostream>
#include "backend/session/session_context.h"
namespace mindspore {
namespace session {


    int StrToInt(const char *env) {
        if (env == nullptr) return 2;
        if (strcmp(env, "0") == 0) return 0;
        if (strcmp(env, "1") == 0) return 1;
        if (strcmp(env, "2") == 0) return 2;
        if (strcmp(env, "3") == 0) return 3;
        if (strcmp(env, "4") == 0) return 4;
        if (strcmp(env, "5") == 0) return 5;
        if (strcmp(env, "6") == 0) return 6;
        if (strcmp(env, "7") == 0) return 7;
        if (strcmp(env, "8") == 0) return 8;
        if (strcmp(env, "9") == 0) return 9;
        if (strcmp(env, "10") == 0) return 10;
        if (strcmp(env, "11") == 0) return 11;
        if (strcmp(env, "12") == 0) return 12;
        return 10;
    }
int GetThreadNums() {
    static const char *env = std::getenv("OMP_NUM_THREADS");
    static int num = StrToInt(env);

    return num;
}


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

      thread_count_ = GetThreadNums();
    thread_pool_ = CreateLiteThreadPool(thread_count_, 1);
  }
}
}  // namespace session
}  // namespace mindspore
