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

#include "inference.h"
#include "session/session_factory.h"

namespace mindspore {
namespace inference {
std::shared_ptr<Session> CreateSession(const char *model_buf, size_t size, const std::string &device,
                                       uint32_t device_id) {
  auto session = std::make_shared<Session>();

  auto ret = session->Init(model_buf, size, device, device_id);
  if (ret != 0) {
    return nullptr;
  }
  return session;
}

int Session::Init(const std::string &device, uint32_t device_id) {
  std::shared_ptr<session::SessionBasic> session_base;
  session_base = session::SessionFactory::Get().Create(device);
  if (session_base == nullptr) {
    MS_LOG(ERROR) << "Session create failed!, please make sure target device:" << device << " is available.";
    return -1;
  }
  session_base->Init(device_id);


  return 0;
}
    uint32_t CompileGraph(const FuncGraphPtr funcGraphPtr)
{
    return  session_base->CompileGraph(funcGraphPtr);
}
int Session::RunGraph(const std::vector<tensor::TensorPtr> &inputs, VectorRef *outputs) {
  session_base->RunGraph(graph_id_, inputs, outputs);
  return 0;
}

}  // namespace inference
}  // namespace mindspore
