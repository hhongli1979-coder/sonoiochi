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

#include "ps/server/parser.h"

namespace mindspore {
namespace ps {
bool CheckHttpMsgSync(HttpMessageHandler *msg) {
  std::string param_sync = msg->GetPathParam("sync");
  if (param_sync != "true" && param_sync != "false") {
    MS_LOG(EXCEPTION) << "Path parameter sync value is invalid:" << param_sync;
  }
  return param_sync == "true";
}

std::string ParseWorkerHttpMsg(HttpMessageHandler *msg) { return msg->GetRequestUri(); }

std::string ParseTrainHttpMsg(HttpMessageHandler *msg) { return msg->GetRequestUri(); }

std::string GetKeyFromPushHttpMsg(HttpMessageHandler *msg) {
  std::string param_key = msg->GetPathParam("key");
  return param_key;
}

PushInputs ParsePushHttpMsg(HttpMessageHandler *msg) {
  PushInputs inputs = {};
  float *lr = new float(std::stof(msg->GetPathParam("lr")));
  PushInput input = {lr, 4};
  inputs.insert(std::make_pair("lr", input));
  return inputs;
}
}  // namespace ps
}  // namespace mindspore