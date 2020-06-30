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

#include "src/session.h"
#include "utils/base_ref.h"
#include "src/fb_to_anf/minnie_build_graph.h"
#include "operator/ops.h"
#include "session/session_factory.h"

namespace mindspore::inference {
int Session::Init(const std::string &device, uint32_t device_id) {
  MS_LOG(ERROR) << "TODO InitSession for device, return nullptr";
  return 0;
}

Session::Session(std::shared_ptr<session::SessionBasic> session_basic) {
  this->session_impl_ = session_basic;
}

uint32_t Session::CompileGraph(const FuncGraphPtr funcGraphPtr) {
  return session_impl_->CompileGraph(NOT_NULL(funcGraphPtr));
}

MultiTensor Session::RunGraph(uint32_t graph_id, const std::vector<std::shared_ptr<inference::MSTensor>> &inputs) {
  MS_LOG(ERROR) << "TODO RunGraph for minnie, return empty vector";
  std::vector<std::vector<std::shared_ptr<inference::MSTensor>>> ret;
  return ret;
}

FuncGraphPtr LoadModel(const char *model_buf, size_t size, const std::string &device) {
  auto anf_graph = std::make_shared<FuncGraph>();
  lite::RunBuildAnfGraph(model_buf, size, anf_graph);
  return anf_graph;
}

std::shared_ptr<Session> CreateSession(const std::string &device, uint32_t device_id) {
  auto trainSession = session::SessionFactory::Get().Create(device);
  //nullptr
  auto session = std::make_shared<mindspore::inference::Session>(trainSession);
  return session;
}
}  // namespace mindspore::inference
