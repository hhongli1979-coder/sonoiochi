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
#include <map>
#include <vector>
#include <string>
#include <functional>
#include <list>
#include <fstream>

#include "pipeline/jit/static_analysis/static_analysis.h"
namespace mindspore {
namespace abstract {

template <typename T1, typename T2, typename T3>
class MSCache {
 public:
  T2 GetData(const T1 &key) {
    std::lock_guard<std::mutex> alock(lock);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second;
    }
    return nullptr;
  }

  void SetData(const T1 &key, const T2 &data) {
    std::lock_guard<std::mutex> alock(lock);
    cache[key] = data;
  }
  void Clear() {
    std::lock_guard<std::mutex> alock(lock);
    cache.clear();
  }
  const T3 GetCache() {
    // std::lock_guard<std::mutex> alock(lock);
    return cache;
  }

 private:
  std::mutex lock;
  T3 cache;
};

class MSResult;
using MSResultPtr = std::shared_ptr<MSResult>;
class MSResult {
 public:
  MSResult(MSResultPtr parent = nullptr, const std::string &name = std::string(""), int type = 0);
  ~MSResult() = default;
  // wait
  const EvalResultPtr GetData();
  // not wait
  const EvalResultPtr TryGetData();
  void IncrCount();
  void MergeData(const EvalResultPtr &aData);
  std::string ToString();

 private:
  static size_t globale_loop;
  std::string firstSetter;
  std::string lastSetter;
  MSResultPtr parent;
  EvalResultPtr data;
  std::mutex lock;
  std::condition_variable conditionVar;
  int branchCount;
  int mergeCount;
  int type;
  std::string name;
};

template <typename T1, typename T3>
class MSResultCacheMgr {
 public:
  MSResultCacheMgr() = default;
  ~MSResultCacheMgr() = default;
  using MSResultCache = MSCache<T1, MSResultPtr, T3>;
  void Clear() { cache.Clear(); }
  void SetValue(const T1 &key, const EvalResultPtr &arg) {
    MS_EXCEPTION_IF_NULL(arg);
    MS_EXCEPTION_IF_NULL(arg->abstract());
    if (arg->abstract()->isa<AbstractInit>()){
      MS_LOG(DEBUG) << key->ToString()<< " = AbstractInit";
      return;
    }
    MSResultPtr msResult = cache.GetData(key);
    if (msResult == nullptr) {
      msResult = std::make_shared<MSResult>();
      cache.SetData(key, msResult);
    }
    msResult->MergeData(arg);
  }
  void InitData(const T1 &key) {
    MSResultPtr msResult = cache.GetData(key);
    if (msResult == nullptr) {
      msResult = std::make_shared<MSResult>();
      cache.SetData(key, msResult);
    }
  }
  MSResultPtr GetData(const T1 &key) { return cache.GetData(key); }
  const T3 GetCache() { return cache.GetCache(); }
  EvalResultPtr GetValue(const T1 &key) {
    MSResultPtr msResult = cache.GetData(key);
    if (msResult != nullptr) {
      return msResult->GetData();
    }
    return nullptr;
  }
  size_t GetSize() { return cache.GetCache().size(); }

 private:
  MSResultCache cache;
};

using MSConfigResultMap = std::unordered_map<AnfNodeConfigPtr, MSResultPtr, AnfNodeConfigHasher, AnfNodeConfigEqual>;
using MSAnalysisCache = MSCache<AnfNodeConfigPtr, MSResultPtr, MSConfigResultMap>;

// AnalysisCache
class AnalysisCacheMgr {
 public:
  static AnalysisCacheMgr *GetInstance();
  // was the Conf Evaluated ?
  // bool Evaled(const AnfNodeConfigPtr &conf);
  // set Eval(conf) to cache
  void set_value(const AnfNodeConfigPtr &conf, const EvalResultPtr &arg);
  // Get Result of Eval(conf).It will be wait for async Eval(conf)
  EvalResultPtr GetValue(const AnfNodeConfigPtr &conf);
  // Dump all the conf and result
  void DumpCache(const std::string &filename);
  // wait for async Eval(conf) to finish.
  void Wait();

  void PushTowait(std::future<void> &&future);
  void updateCaller(const std::string &caller);
  std::string GetThreadid();
  AnalysisCacheMgr();
  ~AnalysisCacheMgr();
  void Clear();
  MSResultPtr GetData(const AnfNodeConfigPtr &conf);
  // Init the conf Data
  void InitData(const AnfNodeConfigPtr &conf, const MSResultPtr &parent = nullptr);
  void InitData(const AnfNodeConfigPtr &conf, const EvalResultPtr &data);

 private:
  std::list<std::future<void>> waiting;
  std::recursive_mutex lock;
  MSAnalysisCache cache;
};
std::string ArgsToString(const AbstractBasePtrList &args_spec_list);

#define MS_BEGINTRACE() MS_LOG(DEBUG) << " INFER:" << AnalysisCacheMgr::GetInstance()->GetThreadid() << ": "
#define MS_ENDTRACE() ""
}  // namespace abstract
}  // namespace mindspore
#endif  // MINDSPORE_MSMSResult_H
