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
#include "include/ms_tensor.h"

namespace mindspore {
using MultiTensor = std::vector<std::vector<std::shared_ptr<tensor::MSTensor>>>;
class VectorRef;
class FuncGraph;
namespace session {
class SessionBasic;
}
}  // namespace mindspore

namespace mindspore::inference {
// TODO error code
//
class MS_API Session {
 public:
  Session() = default;
  uint32_t CompileGraph(std::shared_ptr<FuncGraph> funcGraphPtr);
  MultiTensor RunGraph(uint32_t graph_id, const std::vector<std::shared_ptr<tensor::MSTensor>> &inputs);
  int Init(const std::string &device, uint32_t device_id);

 private:
  std::shared_ptr<session::SessionBasic> session_base_;
  std::vector<uint32_t> graph_id_;
};

std::shared_ptr<Session> MS_API CreateSession(const std::string &device, uint32_t device_id);

std::shared_ptr<FuncGraph> MS_API LoadModel(const char *model_buf, size_t size, const std::string &device);
}  // namespace mindspore::inference

#endif  // INFERENCE_INCLUDE_H_
