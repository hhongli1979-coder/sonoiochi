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

#ifndef MINDSPORE_CORE_EFFECT_INFO_H_
#define MINDSPORE_CORE_EFFECT_INFO_H_

#include <memory>

namespace mindspore {

struct EffectInfo {
  bool detected = false;  // effect info is detected.
  bool memory = false;    // memory side effects, e.g., access global variable.
  bool io = false;        // IO side effects, e.g., print message.
};

// EffectInfoHolder as base class for effect info holders, such as CNode, FuncGraph, etc.
class EffectInfoHolder {
 public:
  EffectInfoHolder() = default;
  virtual ~EffectInfoHolder() = default;

  // We don't copy effect_info.
  EffectInfoHolder(EffectInfoHolder &other) {}
  EffectInfoHolder &operator=(EffectInfoHolder &other) { return *this; }

  EffectInfoHolder(EffectInfoHolder &&other) = default;
  EffectInfoHolder &operator=(EffectInfoHolder &&other) = default;

  // Gets effect info, return null if effect info not set.
  const std::unique_ptr<EffectInfo> &GetEffectInfo() const { return effect_info_; }

  // Set effect info.
  void SetEffectInfo(const EffectInfo &info) {
    if (effect_info_ == nullptr) {
      effect_info_ = std::make_unique<EffectInfo>(info);
      return;
    }
    *effect_info_ = info;
  }

  // Unset effect info.
  void UnsetEffectInfo() { effect_info_ = nullptr; }

 protected:
  std::unique_ptr<EffectInfo> effect_info_;
};

}  // namespace mindspore

#endif  // MINDSPORE_CORE_EFFECT_INFO_H_
