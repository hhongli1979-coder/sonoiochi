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

#ifndef INFERENCE_INCLUDE_H_
#define INFERENCE_INCLUDE_H_
#include <memory>
#include <string>
#include <vector>
#include "include/session.h"
#include "session/cpu_session.h"
#ifdef ENABLE_D
#include "session/ascend_session.h"
#endif

namespace mindspore::inference {
// TODO error code
std::shared_ptr<Session> MSPREDICT_API CreateSession(const std::string &device, uint32_t device_id);

FuncGraphPtr MSPREDICT_API LoadModel(const char *model_buf, size_t size, const std::string &device);
}  // namespace mindspore

#endif  // INFERENCE_INCLUDE_H_
