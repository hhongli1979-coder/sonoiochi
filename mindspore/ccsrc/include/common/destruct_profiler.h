/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DESTRUCT_PROFILER_H_
#define MINDSPORE_CCSRC_RUNTIME_DESTRUCT_PROFILER_H_

#include <typeinfo>
#include <utility>
#include "debug/profiler/profiler.h"
#include "base/base.h"

template <typename T>
bool CheckUseCount(const T& value) {
  using DecayedT = std::decay_t<T>;
  if constexpr (mindspore::is_shared_ptr<DecayedT>::value) {
    MS_LOG(INFO) << "[" << typeid(value).name() << "] this is a shared ptr, use_count: " << value.use_count();
    return value.use_count() == 1;
  } else {
    MS_LOG(INFO) << "[" << typeid(value).name() << "] this is not a shared ptr";
    return false;
  }
}

template <typename T>
void DestructProfile(T& value) {
  if (!CheckUseCount(value)) {
    return;
  }

  MS_LOG(INFO) << "[" << typeid(value).name() << "] destructing...";
  mindspore::runtime::ProfilerRecorder profiler(mindspore::runtime::ProfilerModule::kPynative,
                                                mindspore::runtime::ProfilerEvent::kPostLaunch, typeid(value).name(),
                                                false);
  {
    auto tmp = std::move(value);
    (void)tmp;
  }
  CheckUseCount(value);
}

template <typename... Ts>
void DestructProfileArgs(Ts&&... args);

template <typename T1, typename... Ts>
void DestructProfileArgs(T1& arg, Ts&&... args) {
  DestructProfile(const_cast<std::remove_const_t<T1>&>(arg));
  DestructProfileArgs(args...);
}

template <>
inline void DestructProfileArgs() {}

inline void Mark(const char *name) {
  mindspore::runtime::ProfilerRecorder profiler(mindspore::runtime::ProfilerModule::kPynative,
                                                mindspore::runtime::ProfilerEvent::kPostLaunch, name, false);
}

#endif  // MINDSPORE_CCSRC_RUNTIME_DESTRUCT_PROFILER_H_
