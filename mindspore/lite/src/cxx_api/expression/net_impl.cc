/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/cxx_api/expression/net_impl.h"
#include "src/expression/import.h"

namespace mindspore {

NetImpl::NetImpl(Net *p) {
  pnet_ = p;
}

NetImpl::NetImpl(Graph *g) {
  pnet_ = g->net_.get();
}

Status NetImpl::Import(schema::MetaGraph *mg) {
  lite::Import import;
  net_ = import.ImportMs(mg);
  if (net_ == nullptr) {
    MS_LOG(ERROR) << "Fail to set NetImpl lite::Net";
    return kLiteNullptr;
  }
  return kSuccess;
}

}  // namespace mindspore