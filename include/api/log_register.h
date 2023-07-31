/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_INCLUDE_API_LOG_REGISTER_H
#define MINDSPORE_INCLUDE_API_LOG_REGISTER_H

#include <iostream>
#include <functional>
#include "include/api/types.h"

namespace mindspore {
struct RegisterLogInfo {
  const char *level_;
  const char *file_;
  const char *func_;
  const char *msg_;
  int line_;
};

typedef std::function<int(RegisterLogInfo)> logFuncType;
int RegisterLog(logFuncType log);
}  // namespace mindspore
#endif  // MINDSPORE_INCLUDE_API_LOG_REGISTER_H
