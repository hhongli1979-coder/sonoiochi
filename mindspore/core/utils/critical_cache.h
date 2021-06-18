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

#ifndef MINDSPORE_CORE_UTILS_CRITICAL_CACHE_H_
#define MINDSPORE_CORE_UTILS_CRITICAL_CACHE_H_

#include <sstream>

namespace mindspore {
template <typename KeyType, typename ValueType, typename CacheType>
class CriticalCache {
 public:
  using iterator = typename CacheType::iterator;
  using const_iterator = typename CacheType::const_iterator;

  ValueType get(const KeyType &key) {
    std::lock_guard<std::mutex> lock(lock_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      return it->second;
    }
    return nullptr;
  }

  void set(const KeyType &key, const ValueType &data) {
    std::lock_guard<std::mutex> lock(lock_);
    cache_[key] = data;
  }

  void erase(const KeyType &key) {
    std::lock_guard<std::mutex> lock(lock_);
    (void)cache_.erase(key);
  }

  void clear() {
    std::lock_guard<std::mutex> lock(lock_);
    cache_.clear();
  }

  size_t size() {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.size();
  }

  bool empty() { return size() == 0; }

  std::string dump() {
    std::lock_guard<std::mutex> lock(lock_);
    std::ostringstream buf;
    for (auto &item : cache_) {
      buf << "{" << item.first->ToString() << ":" << item.second->ToString() << "}" << std::endl;
    }
    return buf.str();
  }

  iterator begin() {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.begin();
  }
  iterator end() {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.end();
  }

  const_iterator begin() const {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.cbegin();
  }
  const_iterator end() const {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.cend();
  }

  const_iterator cbegin() const {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.cbegin();
  }
  const_iterator cend() const {
    std::lock_guard<std::mutex> lock(lock_);
    return cache_.cend();
  }

 private:
  mutable std::mutex lock_;
  CacheType cache_;
};
}  // namespace mindspore
#endif  // MINDSPORE_CORE_UTILS_CRITICAL_CACHE_H_
