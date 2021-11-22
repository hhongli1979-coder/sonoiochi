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
#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_ABS_CACHE_H
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_ABS_CACHE_H
#include <string>
#include <utility>
#include <vector>
#include <memory>
#include <unordered_map>
#include "ir/anf.h"

namespace mindspore::pynative {
struct AbsCacheKey {
  size_t prim_hash_value_;
  uint64_t prim_id_;
  PrimitiveWeakPtr prim_;
};

struct AbsCacheKeyHasher {
  size_t operator()(const AbsCacheKey &key) const {
    return hash_combine(key.prim_hash_value_, std::hash<size_t>{}(key.prim_.lock()->attrs().size()));
  }
};

struct AbsCacheKeyEqual {
  bool operator()(const AbsCacheKey &lk, const AbsCacheKey &rk) const {
    if (lk.prim_id_ == rk.prim_id_) {
      return true;
    }
    auto l_prim = lk.prim_.lock();
    auto r_prim = rk.prim_.lock();
    if (l_prim == nullptr || r_prim == nullptr) {
      return true;
    }
    const auto &l_attrs = l_prim->attrs();
    const auto &r_attrs = r_prim->attrs();
    auto all_equal =
      std::all_of(l_attrs.begin(), l_attrs.end(), [&r_attrs](const std::pair<std::string, ValuePtr> &item) {
        auto it = r_attrs.find(item.first);
        if (it == r_attrs.end()) {
          return false;
        }
        if (item.second == it->second) {
          return true;
        }
        return *item.second == *it->second;
      });
    return all_equal;
  }
};

struct PrimAbsInfo {
  abstract::AbstractBasePtr abs;
  bool is_dynamic_shape = false;
  std::unordered_map<std::string, ValuePtr> attrs;
};
using AbstractListMap = std::unordered_map<abstract::AbstractBasePtrList, PrimAbsInfo,
                                           abstract::AbstractBasePtrListHasher, abstract::AbstractBasePtrListEqual>;
using PrimAbsCache = std::unordered_map<AbsCacheKey, AbstractListMap, AbsCacheKeyHasher, AbsCacheKeyEqual>;

// Used for id
struct PyObjectHasher {
  size_t operator()(const py::handle &key) const { return py::hash(key); }
};

struct PyObjectEqual {
  bool operator()(const py::handle &p1, const py::handle &p2) const { return p1 == p2; }
};
using PyObjectIdCache = std::unordered_map<py::handle, std::string, PyObjectHasher, PyObjectEqual>;

struct PrimSignature {
  bool has_dtype_sig;
  std::vector<SignatureEnumDType> dtypes;
  std::unordered_map<SignatureEnumDType, std::vector<size_t>> type_indexes;
};
using ImplicitCastCache = std::unordered_map<std::string, PrimSignature>;
}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_ABS_CACHE_H
