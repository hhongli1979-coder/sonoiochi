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
#include "pybind11/pytypes.h"
#include "utils/hash_map.h"
#include "utils/ms_utils.h"
#include "ir/anf.h"
#include "ir/signature.h"

namespace mindspore {
namespace pynative {
// The following structures used to get output abstract of op from cache
struct AbsCacheKey {
  std::string prim_name_;
  size_t prim_hash_value_;
  mindspore::HashMap<std::string, ValuePtr> prim_attrs_;
};

struct AbsCacheKeyHasher {
  size_t operator()(const AbsCacheKey &key) const { return key.prim_hash_value_; }
};

struct AbsCacheKeyEqual {
  bool operator()(const AbsCacheKey &lk, const AbsCacheKey &rk) const {
    if (lk.prim_name_ != rk.prim_name_) {
      return false;
    }
    return common::IsAttrsEqual(lk.prim_attrs_, rk.prim_attrs_);
  }
};

struct PrimAbsInfo {
  abstract::AbstractBasePtr abs;
  bool is_dynamic_shape = false;
  mindspore::HashMap<std::string, ValuePtr> attrs;
};
using AbstractListMap = std::unordered_map<abstract::AbstractBasePtrList, PrimAbsInfo,
                                           abstract::AbstractBasePtrListHasher, abstract::AbstractBasePtrListEqual>;
using PrimAbsCache = std::unordered_map<AbsCacheKey, AbstractListMap, AbsCacheKeyHasher, AbsCacheKeyEqual>;

// Used to get input abstract of op from cache
// Key is id of input obj, value is the abstract of input obj
using NodeAbsCache = mindspore::HashMap<std::string, abstract::AbstractBasePtr>;

// Used to cache implicit cast info according to primitive
// Key is primitive name, value is the implicit cast info
struct PrimSignature {
  bool has_dtype_sig;
  std::vector<SignatureEnumDType> dtypes;
  mindspore::HashMap<SignatureEnumDType, std::vector<size_t>> type_indexes;
};
using ImplicitCastCache = mindspore::HashMap<std::string, PrimSignature>;

constexpr int64_t default_num = 3000;
enum class ObjType : size_t {
  kTensor = 0,
};

class ObjectPool {
 public:
  static ObjectPool &GetInstance() {
    static ObjectPool ins;
    return ins;
  }

  template <typename T>
  class ObjWrap {
   public:
    template <typename... Args>
    void CreatObj(int64_t create_num, ObjType obj_type, Args... args) {
      type_ = obj_type;
      for (int64_t i = 0; i < create_num; ++i) {
        (void)obj_list_.emplace_back(std::make_shared<T>(std::forward<Args>(args)...));
        ++vec_size_;
      }
    }

    std::shared_ptr<T> GetObj() {
      if (index_ >= vec_size_) {
        return nullptr;
      }
      return obj_list_[index_++];
    }

    void Reset() {
      index_ = 0;
      if (type_ == ObjType::kTensor) {
        for (const auto &item : obj_list_) {
          item->set_auto_grad_meta_data(nullptr);
          item->set_param_info(nullptr);
        }
      }
    }

    int64_t Size() { return vec_size_; }

   private:
    ObjType type_;
    int64_t index_ = 0;
    int64_t vec_size_ = 0;
    std::vector<std::shared_ptr<T>> obj_list_{};
  };

  template <typename T, typename... Args>
  void Create(ObjType obj_type, Args... args) {
    std::shared_ptr<ObjWrap<T>> obj_wrap;
    bool is_ever_create = true;
    const auto it = obj_map_.find(obj_type);
    if (it == obj_map_.end()) {
      obj_wrap = std::make_shared<ObjWrap<T>>();
      obj_map_[obj_type] = obj_wrap;
      is_ever_create = false;
    } else {
      obj_wrap = std::static_pointer_cast<ObjWrap<T>>(it->second);
    }
    int64_t create_num = is_ever_create ? (default_num) : (obj_wrap->Size() * 2);
    MS_LOG(DEBUG) << "Create " << obj_type << " obj now, num is " << create_num;
    obj_wrap->CreatObj(create_num, obj_type, std::forward<Args>(args)...);
  }

  template <typename T>
  std::shared_ptr<T> GetObj(ObjType obj_type) {
    const auto it = obj_map_.find(obj_type);
    if (it == obj_map_.end()) {
      TriggerCreate<T>(obj_type);
      return GetObj<T>(obj_type);
    }
    auto t = std::static_pointer_cast<ObjWrap<T>>(it->second)->GetObj();
    if (t == nullptr) {
      TriggerCreate<T>(obj_type);
      return GetObj<T>(obj_type);
    }
    return t;
  }

  template <typename T>
  void TriggerCreate(ObjType obj_type) {
    if (obj_type == ObjType::kTensor) {
      Create<T>(obj_type, 0);
    }
  }

  void Reset() {
    for (auto &[k, v] : obj_map_) {
      if (k == ObjType::kTensor) {
        std::static_pointer_cast<ObjWrap<tensor::Tensor>>(v)->Reset();
      }
    }
  }

  void Clear() { obj_map_.clear(); }

 private:
  mindspore::HashMap<ObjType, std::shared_ptr<void>> obj_map_{};
};
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_ABS_CACHE_H
