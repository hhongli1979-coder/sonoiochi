/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_STATIC_ANALYSIS_MSRESULT_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_STATIC_ANALYSIS_MSRESULT_H_

#include <iostream>
#include <utility>
#include <future>
#include <thread>
#include <memory>
#include <unordered_map>
#include <vector>
#include <string>
#include <functional>
#include <list>
#include <fstream>

#include "pipeline/jit/static_analysis/static_analysis.h"

namespace mindspore {
namespace abstract {
template <typename KeyType, typename ValueType, typename CacheType>
class AsyncCache {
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

  void clear() {
    std::lock_guard<std::mutex> lock(lock_);
    cache_.clear();
  }

  size_t size() { return cache_.size(); }

  bool empty() { return size() == 0; }

  std::string dump() {
    std::ostringstream buf;
    for (auto &item : cache_) {
      buf << "{" << item.first->ToString() << ":" << item.second->ToString() << "}" << std::endl;
    }
    return buf.str();
  }

  iterator begin() { return cache_.begin(); }
  iterator end() { return cache_.end(); }

  const_iterator begin() const { return cache_.cbegin(); }
  const_iterator end() const { return cache_.cend(); }

  const_iterator cbegin() const { return cache_.cbegin(); }
  const_iterator cend() const { return cache_.cend(); }

 private:
  std::mutex lock_;
  CacheType cache_;
};

class AsyncEvalResult;
using AsyncEvalResultPtr = std::shared_ptr<AsyncEvalResult>;

using EvaluatorCacheMap =
  std::unordered_map<AbstractBasePtrList, AsyncEvalResultPtr, AbstractBasePtrListHasher, AbstractBasePtrListEqual>;
using AsyncEvalResultCache = AsyncCache<AbstractBasePtrList, AsyncEvalResultPtr, EvaluatorCacheMap>;

class AsyncEvalResult {
 public:
  explicit AsyncEvalResult(const AsyncEvalResultPtr &parent = nullptr, const std::string &name = std::string(""),
                           int type = 0);
  ~AsyncEvalResult() = default;
  // wait
  EvalResultPtr GetResult();
  // not wait
  EvalResultPtr TryGetResult(int ms = 0);
  void IncCount();
  void JoinResult(const EvalResultPtr &result);
  std::string ToString();

 private:
  std::string first_setter_;
  std::string last_setter_;
  AsyncEvalResultPtr parent_;
  EvalResultPtr result_;
  std::mutex lock_;
  std::condition_variable condition_var_;
  int branch_count_;
  int merge_count_;
  int type_;
  std::string name_;
};

class EvaluatorCacheMgr {
 public:
  EvaluatorCacheMgr() = default;
  ~EvaluatorCacheMgr() = default;

  void Clear() { async_eval_result_cache_.clear(); }

  AsyncEvalResultCache &GetCache() { return async_eval_result_cache_; }

  EvalResultPtr GetValue(const AbstractBasePtrList &key) {
    AsyncEvalResultPtr async_eval_result = async_eval_result_cache_.get(key);
    if (async_eval_result != nullptr) {
      return async_eval_result->GetResult();
    }
    return nullptr;
  }
  void SetValue(const AbstractBasePtrList &key, const EvalResultPtr &arg) {
    AsyncEvalResultPtr async_eval_result = async_eval_result_cache_.get(key);
    if (async_eval_result == nullptr) {
      async_eval_result = std::make_shared<AsyncEvalResult>();
      async_eval_result_cache_.set(key, async_eval_result);
    }
    async_eval_result->JoinResult(arg);
  }

  size_t GetSize() { return async_eval_result_cache_.size(); }

 private:
  AsyncEvalResultCache async_eval_result_cache_;
};

// AnalysisCache
class AnalysisResultCacheMgr {
 public:
  ~AnalysisResultCacheMgr() = default;
  AnalysisResultCacheMgr(const AnalysisResultCacheMgr &) = delete;
  AnalysisResultCacheMgr &operator=(const AnalysisResultCacheMgr &) = delete;
  static AnalysisResultCacheMgr &GetInstance();

  using AnalysisConfigAsyncResultMap =
    std::unordered_map<AnfNodeConfigPtr, AsyncEvalResultPtr, AnfNodeConfigHasher, AnfNodeConfigEqual>;
  using AnalysisConfigAsyncResultCache = AsyncCache<AnfNodeConfigPtr, AsyncEvalResultPtr, AnalysisConfigAsyncResultMap>;

  void SetValue(const AnfNodeConfigPtr &conf, const EvalResultPtr &arg);
  EvalResultPtr GetValue(const AnfNodeConfigPtr &conf, const bool &wait = true);

  // Dump all the conf and result
  void DumpCache(const std::string &filename);
  // Wait for async Eval(conf) to finish.
  void Wait();

  void PushTowait(const std::shared_future<EvalResultPtr> &future);
  void PushTodo(const AnfNodeConfigPtr &conf);
  void Todo();
  static void UpdateCaller(const std::string &caller);
  static void SetCallerAsync(const AsyncEvalResultPtr &asyncCaller);
  static void NotifyAsyncCaller(const EvalResultPtr &result);
  static void SetCallerNodeConf(const AnfNodeConfigPtr &conf);
  static std::string &GetThreadid();
  void Clear();

  // Init the conf Data
  void InitValue(const AnfNodeConfigPtr &conf, const AsyncEvalResultPtr &parent = nullptr);
  void InitSwitchValue(const AnfNodeConfigPtr &conf);
  EvalResultPtr GetSwitchValue(const AnfNodeConfigPtr &conf);
  void SetSwitchValue(const AnfNodeConfigPtr &conf, const EvalResultPtr vale);

 private:
  AnalysisResultCacheMgr() = default;

  std::list<std::shared_future<EvalResultPtr>> waiting_;
  std::list<AnfNodeConfigPtr> todo_;
  std::recursive_mutex lock_;
  AnalysisConfigAsyncResultCache cache_;
  AnalysisConfigAsyncResultCache switch_cache_;
};
std::string ArgsToString(const AbstractBasePtrList &args_spec_list);

#define MS_BEGINTRACE() MS_LOG(DEBUG) << " INFER:" << AnalysisResultCacheMgr::GetThreadid() << ": "
}  // namespace abstract
}  // namespace mindspore
#endif  // MINDSPORE_MSMSResult_H
