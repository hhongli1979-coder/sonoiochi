/**
* Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_MINDSPORE_CORE_UTILS_CYCLENODE_H_
#define MINDSPORE_MINDSPORE_CORE_UTILS_CYCLENODE_H_
#include <memory>

namespace mindspore {
class CycleBreaker;

class CycleNode {
 public:
  CycleNode();
  virtual ~CycleNode();
  virtual std::shared_ptr<CycleNode> GetSharedPtr() = 0;
  virtual void ClearContent() = 0;
  void ResetBreaker() { break_ = nullptr; }

 private:
  CycleBreaker *break_{nullptr};
};
}

#endif  // MINDSPORE_MINDSPORE_CORE_UTILS_CYCLENODE_H_
