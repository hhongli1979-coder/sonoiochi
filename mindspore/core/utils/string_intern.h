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

#ifndef MINDSPORE_CORE_UTILS_STRING_INTERN_H_
#define MINDSPORE_CORE_UTILS_STRING_INTERN_H_

#include <string>
#include <mutex>
#include <unordered_set>
#include <memory>
#include "utils/visible.h"

namespace mindspore::utils {

class StringIntern {
 public:
  class InternedString {
   public:
    explicit InternedString(const std::string &str) : ptr_(std::make_unique<std::string>(str)) {}
    ~InternedString() = default;
    const std::string *ptr() const { return ptr_.get(); }
    const std::string &ref() const { return *ptr_; }

   private:
    std::unique_ptr<std::string> ptr_;
  };

  struct InternedStringHash {
    std::size_t operator()(const InternedString &s) const noexcept { return std::hash<std::string>()(s.ref()); }
  };

  struct InternedStringEqual {
    bool operator()(const InternedString &a, const InternedString &b) const {
      return (&a == &b) || (a.ptr() == b.ptr()) || (a.ref() == b.ref());
    }
  };

  const std::string *GetPtr(const std::string &str) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto result = string_pool_.emplace(str);
    return result.first->ptr();
  }

  MS_EXPORT static StringIntern &instance() {
    static StringIntern the_instance;
    return the_instance;
  }

  MS_EXPORT static const std::string *get(const std::string &str) { return instance().GetPtr(str); }

  ~StringIntern() = default;

 private:
  StringIntern() = default;
  StringIntern(const StringIntern &other) = delete;
  StringIntern(StringIntern &&other) = delete;

  std::unordered_set<InternedString, InternedStringHash, InternedStringEqual> string_pool_;
  std::mutex mutex_;
};

}  // namespace mindspore::utils

#endif  // MINDSPORE_CORE_UTILS_STRING_INTERN_H_
