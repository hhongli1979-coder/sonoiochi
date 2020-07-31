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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_EXECUTOR_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_EXECUTOR_H_

#include <memory>
#include "ir/anf.h"

namespace mindspore {
namespace device {
class Executor {
 public:
  Executor(void *stream, const CNodePtr &cnode_ptr) : stream_(stream), cnode_ptr_(cnode_ptr) {}
  virtual ~Executor() = default;
  virtual bool InferShape() = 0;
  virtual bool UpdateArgs() = 0;
  virtual bool Execute() = 0;
  virtual bool IsDynamicShape() = 0;

 protected:
  void *stream_;
  const CNodePtr cnode_ptr_;
};
using ExecutorPtr = std::shared_ptr<Executor>;
}  // namespace device
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_EXECUTOR_H_
