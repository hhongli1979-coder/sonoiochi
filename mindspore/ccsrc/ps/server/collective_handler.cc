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

#include "ps/server/collective_handler.h"

namespace mindspore {
namespace ps {
void CollHandler::Init(std::shared_ptr<TcpComm> comm) {
  InternalComm::Init(comm);
  return;
}

std::string CollHandler::Serialize(void *data, size_t size) {
  CollectiveData coll_data;
  coll_data.set_data(reinterpret_cast<char *>(data), size);
  return coll_data.SerializeAsString();
}

void CollHandler::Deserialize(const std::string &input, void *data, size_t size) {
  CollectiveData coll_data;
  coll_data.ParseFromString(input);
  auto &tmp_data = coll_data.data();
  if (tmp_data.size() != size) {
    MS_LOG(EXCEPTION) << "Deserailize data size is not matched:collective data size is " << tmp_data.size()
                      << ", expected size is " << size;
    return;
  }
  int ret = memcpy_s(data, size, const_cast<char *>(tmp_data.c_str()), tmp_data.size());
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Deserailize data size memcpy_s failed.";
    return;
  }
}
}  // namespace ps
}  // namespace mindspore