/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "utils/actorpbc.h"

namespace mindspore {
ActorPBC::ActorPBC(const std::string &name) : ActorBase(name) {}

ActorPBC::~ActorPBC() {}

int ActorPBC::SendMsg(const AID &to, const ProtobufCMessage *message, const std::string &msgName, bool remoteLink) {
  std::string name;
  if (msgName.empty()) {
    if (strlen(message->descriptor->name) != 0) {
      name = message->descriptor->name;
    } else {
      return PB_MSG_NO_NAME;
    }
  } else {
    name = msgName;
  }

  auto msgLen = protobuf_c_message_get_packed_size(message);
  if (msgLen == 0) {
    return PB_MSG_NO_NAME;
  }
  std::string body(msgLen, '\0');
  uint8_t *data = reinterpret_cast<uint8_t *>(&body[0]);
  (void)protobuf_c_message_pack(message, data);

  return Send(to, std::move(name), std::move(body), remoteLink);
}

}  // namespace mindspore
