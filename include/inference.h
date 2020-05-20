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

namespace mindspore {
namespace inference {

// TODO error code

class session::SessionBasic;

class MSPREDICT_API Session {
 public:
  Session() {}
  int Init(const char *model_buf, size_t size, const std::string &device, uint32_t device_id);
  int RunGraph(const std::vector<tensor::TensorPtr> &inputs, VectorRef *outputs);

 private:
  std::shared_ptr<session::SessionBasic> session_base_;
  uint32_t graph_id_;
};

std::shared_ptr<Session> MSMINNIE_API CreateSession(const char *model_buf, size_t size, const std::string &device,
                                                    uint32_t device_id);
}  // namespace inference
}  // namespace mindspore

#endif  // INFERENCE_INCLUDE_H_
