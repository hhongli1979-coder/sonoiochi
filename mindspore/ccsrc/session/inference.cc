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

#include "include/inference.h"
#include "include/session.h"
#include "session/session_factory.h"
#ifdef ENABLE_D
#include "session/ascend_session.h"
#else
#include "session/cpu_session.h"
#endif

namespace mindspore::inference {
std::shared_ptr<Session> CreateSession(const std::string &device, uint32_t device_id) {
  auto session = std::make_shared<Session>();

  auto ret = session->Init(device, device_id);
  if (ret != 0) {
    return nullptr;
  }
  return session;
}

FuncGraphPtr LoadModel(const char *model_buf, size_t size, const std::string &device) {
  auto primitive = prim::kPrimScalarAdd;
  FuncGraphPtr fg = std::make_shared<FuncGraph>();
  Parameter param(fg);
  std::vector<AnfNodePtr> params;
  CNode app_1(params, fg);
  params.push_back(NewValueNode(primitive));
  params.push_back(AnfNodePtr(new Parameter(param)));
  CNode app(params, fg);
  return fg;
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

uint32_t Session::CompileGraph(const FuncGraphPtr funcGraphPtr) { return session_base_->CompileGraph(NOT_NULL(funcGraphPtr)); }

int Session::RunGraph(uint32_t graph_id, const std::vector<tensor::TensorPtr> &inputs, VectorRef *outputs) {
  session_base_->RunGraph(graph_id, inputs, outputs);
  return 0;
}

}  // namespace mindspore
