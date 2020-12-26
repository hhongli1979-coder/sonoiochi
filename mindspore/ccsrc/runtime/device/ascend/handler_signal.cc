/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include <signal.h>
#include <iostream>
#include "handler_signal.h"
#include "utils/log_adapter.h"

namespace mindspore {
void Reigsterhandlers(void(*func)(int, siginfo_t *, void *)){
  struct sigaction new_int_action;
  new_int_action.sa_sigaction = func;
  (void)sigemptyset(&new_int_action.sa_mask);
  new_int_action.sa_flags = SA_RESTART | SA_SIGINFO;
  (void)sigaction(SIGINT, &new_int_action, nullptr);
  (void)sigaction(SIGTERM, &new_int_action, nullptr);
}

void IntHandler(int sig_num,siginfo_t *sig_info, void *context){
  MS_LOG_EXCEPTION<< "Exit";
}

void ReleaseHandler(int sig_num, siginfo_t *sig_info, void *context){}
}