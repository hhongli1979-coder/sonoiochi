/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_MINDRT_RUNTIME_CORE_AFFINITY_H_
#define MINDSPORE_CORE_MINDRT_RUNTIME_CORE_AFFINITY_H_

#include <memory>
#include <vector>
#include "mindrt/src/thread/threadpool.h"

namespace mindspore {

#define BIND_CORE
#ifdef BIND_CORE

class CoreAffinity {
 public:
  CoreAffinity() = default;
  ~CoreAffinity() = default;

  static int SetCoreAffinity(const std::vector<std::unique_ptr<Worker>> &workers) { return 0; }
};

}  // namespace mindspore

#endif
#endif  // MINDSPORE_CORE_MINDRT_RUNTIME_CORE_AFFINITY_H_
