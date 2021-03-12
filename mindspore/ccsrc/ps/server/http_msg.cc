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

#include "ps/server/http_msg.h"

namespace mindspore {
namespace ps {
HttpMsg::HttpMsg(std::shared_ptr<HttpMessageHandler> http_msg) : http_msg_(http_msg) {}

unsigned char *HttpMsg::data() const {
  unsigned char *buf;
  (void)http_msg_->GetPostMsg(&buf);
  return reinterpret_cast<unsigned char *>(buf);
}

size_t HttpMsg::len() const {
  unsigned char *buf;
  return http_msg_->GetPostMsg(&buf);
}

void HttpMsg::HttpRespond(unsigned char *data, size_t len, int code) { http_msg_->QuickResponse(code, data, len); }
}  // namespace ps
}  // namespace mindspore