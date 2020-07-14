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

#ifndef MINDSPORE_CCSRC_UTILS_HASHING_H_
#define MINDSPORE_CCSRC_UTILS_HASHING_H_

#include <initializer_list>
#include <cstdint>
#include <type_traits>
#include <string>
#include <map>
#include <unordered_set>
#include <utility>

namespace mindspore {
typedef std::size_t uint64;
inline uint64 hash64_fvn1a(const void *data, std::size_t data_size) {
  const char *data_str = static_cast<const char *>(data);
  uint64 hash_code = 14695981039346656037ull;
  while (data_size--) hash_code = (*data_str++ ^ hash_code) * 1099511628211ull;
  return hash_code;
}

inline uint64 hash64_fvn1a(const std::string& strs) {
  return hash64_fvn1a(strs.data(), strs.size());
}

inline uint64 hash_combine(uint64 a, uint64 b) { return a ^ (b + 0x9e3779b97f4a7800ULL + (a << 10) + (a >> 4)); }

template <class T, class... Args>
typename std::enable_if<std::is_same<T, uint64>::value, T>::type hash_combine(T a, Args... args) {
  return hash_combine(a, hash_combine(args...));
}

inline std::size_t hash_combine(const std::initializer_list<std::size_t> &hash_vals) {
  std::size_t hash_sum = 0;
  for (auto hash_val : hash_vals) {
    hash_sum = hash_combine(hash_sum, hash_val);
  }
  return hash_sum;
}
class AnfNode;
class FuncGraph;
class HashMapCache {
 public:
  static HashMapCache* get_instance() {
    if (!instance) { instance = new HashMapCache(); }
    return instance;
  }
  std::pair<bool, std::size_t> get_hash(const AnfNode * key) const {
    auto it = hash_map_cache_.find(key);
    if (it == hash_map_cache_.end()) { return std::make_pair(false, 0); }
    return std::make_pair(true, it->second);
  }
  void insert(const std::pair<const AnfNode *, std::size_t> key_hash) {
    hash_map_cache_.insert(key_hash);
    return;
  }
  void erase(const AnfNode * key) {
    hash_map_cache_.erase(key);
    return;
  }
  void clear() {
    hash_map_cache_.clear();
    return;
  }
  void insert_caller(const FuncGraph * ptr) {
    caller_cache_.insert(ptr);
  }
  bool is_caller(const FuncGraph * ptr) {
    return caller_cache_.find(ptr) != caller_cache_.end();
  }
  void erase_caller(const FuncGraph * ptr) {
    caller_cache_.erase(ptr);
  }

 private:
  static HashMapCache* instance;
  std::map<const AnfNode *, std::size_t> hash_map_cache_;
  std::unordered_set<const FuncGraph *> caller_cache_;
  HashMapCache() {}
  ~HashMapCache() {}
};

}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_UTILS_HASHING_H_
