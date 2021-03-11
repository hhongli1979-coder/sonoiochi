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

#ifndef MINDSPORE_CCSRC_PS_SERVER_HTTP_MSG_H_
#define MINDSPORE_CCSRC_PS_SERVER_HTTP_MSG_H_

#include "ps/common/common.h"
#include "ps/server/message.h"
#include "ps/core/http_message_handler.h"

namespace mindspore {
namespace ps {
class HttpMsg : public Message {
 public:
  HttpMsg(std::shared_ptr<HttpMessageHandler> http_msg);
  ~HttpMsg() override = default;
  unsigned char *data() const;
  size_t len() const;
  void HttpRespond(unsigned char *data, size_t len, int code);

 private:
  std::shared_ptr<HttpMessageHandler> http_msg_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_HTTP_MSG_H_