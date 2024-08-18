/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_CORE_GRAPH_KERNEL_PASS_HOLDER_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_CORE_GRAPH_KERNEL_PASS_HOLDER_H_

#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "include/backend/optimizer/pass.h"
#include "include/backend/visible.h"

namespace mindspore::graphkernel {
enum Backend : char { Common, Cpu, Gpu, Ascend };

class BACKEND_EXPORT TransformPassHolder {
 public:
  TransformPassHolder() = default;
  virtual ~TransformPassHolder() = default;
  virtual std::vector<opt::PassPtr> GetFusionPasses() = 0;
};
using PassHolderPtr = std::shared_ptr<TransformPassHolder>;

class BACKEND_EXPORT GraphKenrelPassRepo {
 public:
  GraphKenrelPassRepo() = default;
  GraphKenrelPassRepo(const GraphKenrelPassRepo &flags) = delete;
  GraphKenrelPassRepo(GraphKenrelPassRepo &&flags) = delete;
  GraphKenrelPassRepo &operator=(const GraphKenrelPassRepo &flags) = delete;
  GraphKenrelPassRepo &operator=(GraphKenrelPassRepo &&flags) = delete;
  virtual ~GraphKenrelPassRepo() = default;

  static GraphKenrelPassRepo &GetInstance();

  void Reg(Backend backend, const std::function<PassHolderPtr()> &create_fn) {
    if (auto iter = transform_passes_.find(backend); iter != transform_passes_.end()) {
      MS_LOG(EXCEPTION) << "Transform passed for backend " << backend << " is already registered!";
    } else {
      (void)transform_passes_.emplace(backend, create_fn());
    }
  }

  PassHolderPtr Get(Backend backend) {
    if (auto iter = transform_passes_.find(backend); iter == transform_passes_.end()) {
      return nullptr;
    } else {
      return iter->second;
    }
  }

 private:
  std::map<Backend, PassHolderPtr> transform_passes_;
};

class TransformPassImplRegister {
 public:
  explicit TransformPassImplRegister(Backend backend, const std::function<PassHolderPtr()> &fn) noexcept {
    GraphKenrelPassRepo::GetInstance().Reg(backend, fn);
  }
  ~TransformPassImplRegister() = default;
};

#define GRAPH_KERNEL_PASS_HOLDER_REGISTER_IMPL(backend, cls, cnt)                                          \
  static_assert(std::is_same<mindspore::graphkernel::Backend, decltype(backend)>::value);                  \
  static_assert(std::is_base_of<mindspore::graphkernel::TransformPassHolder, cls>::value,                  \
                #cls " must be derived from TransformPassHolder");                                         \
  const mindspore::graphkernel::TransformPassImplRegister callback_##cnt(backend, []() noexcept {          \
    return std::static_pointer_cast<mindspore::graphkernel::TransformPassHolder>(std::make_shared<cls>()); \
  })

#define GRAPH_KERNEL_PASS_HOLDER_REGISTER(backend, cls) \
  GRAPH_KERNEL_PASS_HOLDER_REGISTER_IMPL(backend, cls, __COUNTER__)
}  // namespace mindspore::graphkernel
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_CORE_GRAPH_KERNEL_PASS_HOLDER_H_
