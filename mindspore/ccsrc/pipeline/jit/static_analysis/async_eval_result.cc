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

#include "pipeline/jit/static_analysis/async_eval_result.h"
#include <chrono>
#include "utils/symbolic.h"
#include "debug/common.h"
#include "pipeline/jit/base.h"
#include "utils/utils.h"
#include "abstract/utils.h"

namespace mindspore {
namespace abstract {
thread_local static std::string local_threadid;
thread_local static AsyncEvalResultPtr local_caller_asyncResult;
thread_local static AnfNodeConfigPtr local_caller_NodeConf;

AsyncEvalResult::AsyncEvalResult(const AsyncEvalResultPtr &parent, const std::string &name, int type)
    : parent_(parent), type_(type), name_(name) {
  if (parent != nullptr) {
    parent->IncCount();
  }
  merge_count_ = 0;
  branch_count_ = 0;
}

EvalResultPtr AsyncEvalResult::TryGetResult(int ms) {
  std::unique_lock<std::mutex> lock(lock_);
  if (merge_count_ > 0 || ms == 0) {
    return result_;
  }
  auto time = std::chrono::microseconds(ms);
  // wait for ms.
  (void)condition_var_.wait_for(lock, time, [this] { return merge_count_ > 0; });
  return result_;
}

EvalResultPtr AsyncEvalResult::GetResult() {
  std::unique_lock<std::mutex> lock(lock_);
  static int maxCout = 10000;
  if (++branch_count_ > maxCout) {
    MS_LOG(WARNING) << " The Node has been visited for " << maxCout << "  conf: " << name_;
    maxCout *= 2;
  }
  if (merge_count_ > 0) {
    return result_;
  }
  MS_LOG(DEBUG) << "waiting for data of " << name_;
  auto time = std::chrono::seconds(30);
  auto condition = condition_var_.wait_for(lock, time, [this] { return merge_count_ > 0; });
  if (condition) {
    MS_BEGINTRACE() << "graph_: " << this->first_setter_ << ":TrigData()->" << AnalysisResultCacheMgr::GetThreadid()
                    << ":GetData()[style = dotted];";
    return result_;
  }
  MS_LOG(ERROR) << "Get data of " << name_ << " is time out.";
  return nullptr;
}

std::string AsyncEvalResult::ToString() {
  std::ostringstream buffer;
  std::lock_guard<std::mutex> lock(lock_);
  buffer << (result_ == nullptr ? "NOT SET" : result_->abstract()->ToString()) << " first setter:" << first_setter_
         << " last :" << last_setter_;
  return buffer.str();
}

void AsyncEvalResult::JoinResult(const EvalResultPtr &result) {
  MS_EXCEPTION_IF_NULL(result);
  {
    std::lock_guard<std::mutex> lock(lock_);
    last_setter_ = AnalysisResultCacheMgr::GetThreadid();
    if (result_ == nullptr) {
      first_setter_ = last_setter_;
    }
    result_ = result;
    ++merge_count_;
  }
  condition_var_.notify_all();
  if (parent_ != nullptr) {
    parent_->JoinResult(result_);
  }
}

void AsyncEvalResult::IncCount() {
  std::lock_guard<std::mutex> lock(lock_);
  branch_count_++;
}

void AnalysisResultCacheMgr::Clear() {
  cache_.clear();
  switch_cache_.clear();
  todo_.clear();
}

bool IsIntermediateAbstract_(const AbstractBasePtr &arg_spec) {
  if (dyn_cast<AbstractScalar>(arg_spec)) {
    auto v = arg_spec->GetValueTrack();
    if (v->isa<SymbolicKeyInstance>()) {
      return true;
    }
  }
  return false;
}

AbstractBasePtr IntermediateJoin_(const AbstractBasePtr &arg1, const AbstractBasePtr &arg2) {
  if (dyn_cast<AbstractScalar>(arg1) && dyn_cast<AbstractScalar>(arg2)) {
    return arg1->Join(arg2);
  }
  return nullptr;
}

void AnalysisResultCacheMgr::SetValue(const AnfNodeConfigPtr &conf, const EvalResultPtr &arg) {
  MS_EXCEPTION_IF_NULL(conf);
  if (arg == nullptr || arg->abstract() == nullptr) {
    MS_LOG(WARNING) << conf->ToString() << " value is nullptr";
  }
  AsyncEvalResultPtr async_eval_result = cache_.get(conf);
  if (async_eval_result == nullptr) {
    async_eval_result = std::make_shared<AsyncEvalResult>(nullptr, conf->ToString());
    async_eval_result->JoinResult(arg);
    cache_.set(conf, async_eval_result);
  } else {
    async_eval_result->JoinResult(arg);
  }
  // Set intermediate abstract value.
  if (IsIntermediateAbstract_(arg->abstract())) {
    if (conf->node()->intermediate_abstract() == nullptr) {
      conf->node()->set_intermediate_abstract(arg->abstract());
      MS_LOG(DEBUG) << "Set intermediate abstract: " << arg->abstract()->ToString();
    } else {
      auto old_spec = conf->node()->intermediate_abstract();
      auto joined_spec = IntermediateJoin_(arg->abstract(), old_spec);
      conf->node()->set_intermediate_abstract(joined_spec);
      MS_LOG(DEBUG) << "Set joined intermediate abstract:\nold_spec:\t\t" << old_spec->ToString() << "\nnew_spec:\t\t"
                    << arg->abstract()->ToString() << "\njoined_spec:\t"
                    << (joined_spec != nullptr ? joined_spec->ToString() : "nullptr");
    }
  }
}

void AnalysisResultCacheMgr::InitValue(const AnfNodeConfigPtr &conf, const AsyncEvalResultPtr &parent) {
  AsyncEvalResultPtr async_eval_result = cache_.get(conf);
  if (async_eval_result == nullptr) {
    async_eval_result = std::make_shared<AsyncEvalResult>(parent, conf->ToString());
    cache_.set(conf, async_eval_result);
  }
}
void AnalysisResultCacheMgr::SetCallerNodeConf(const AnfNodeConfigPtr &conf) { local_caller_NodeConf = conf; }
EvalResultPtr AnalysisResultCacheMgr::GetValue(const AnfNodeConfigPtr &conf, const bool &wait) {
  AsyncEvalResultPtr async_eval_result = cache_.get(conf);
  // Conf has been visited and set value.
  if (async_eval_result != nullptr) {
    if (!wait) {
      return async_eval_result->TryGetResult();
    }
    return async_eval_result->GetResult();
  }
  return nullptr;
}

AnalysisResultCacheMgr &AnalysisResultCacheMgr::GetInstance() {
  static AnalysisResultCacheMgr instance;
  return instance;
}

void AnalysisResultCacheMgr::DumpCache(const std::string &filename) {
  auto path = pipeline::GetSaveGraphsPathName(Common::AddId(filename, ".cache"));

  auto realpath = Common::GetRealPath(path);
  if (!realpath.has_value()) {
    MS_LOG(ERROR) << "Get real path failed. path=" << path;
    return;
  }
  ChangeFileMode(realpath.value(), S_IRWXU);
  std::ofstream fout(realpath.value());
  if (!fout.is_open()) {
    MS_LOG(ERROR) << "Open dump file '" << realpath.value() << "' failed!";
    return;
  }
  fout << cache_.dump();
  fout.close();
  // set file mode to read only by user
  ChangeFileMode(realpath.value(), S_IRUSR);
}

void AnalysisResultCacheMgr::SetCallerAsync(const AsyncEvalResultPtr &asyncCaller) {
  local_caller_asyncResult = asyncCaller;
}
void AnalysisResultCacheMgr::NotifyAsyncCaller(const EvalResultPtr &result) {
  if (local_caller_asyncResult != nullptr) {
    local_caller_asyncResult->JoinResult(result);
  }
}
void AnalysisResultCacheMgr::UpdateCaller(const std::string &caller) {
  std::ostringstream buffer;
  buffer << caller << "." << std::this_thread::get_id();
  local_threadid = buffer.str();
}
std::string &AnalysisResultCacheMgr::GetThreadid() { return local_threadid; }

void AnalysisResultCacheMgr::PushTowait(const std::shared_future<EvalResultPtr> &future) {
  std::lock_guard<std::recursive_mutex> lock(lock_);
  waiting_.push_back(future);
}
void AnalysisResultCacheMgr::PushTodo(const AnfNodeConfigPtr &conf) {
  std::lock_guard<std::recursive_mutex> lock(lock_);
  todo_.push_back(conf);
}

void AnalysisResultCacheMgr::InitSwitchValue(const AnfNodeConfigPtr &conf) {
  std::lock_guard<std::recursive_mutex> lock(lock_);
  AsyncEvalResultPtr async_eval_result = switch_cache_.get(conf);
  if (async_eval_result == nullptr) {
    async_eval_result = std::make_shared<AsyncEvalResult>(nullptr, conf->ToString());
    switch_cache_.set(conf, async_eval_result);
  }
}
EvalResultPtr AnalysisResultCacheMgr::GetSwitchValue(const AnfNodeConfigPtr &conf) {
  AsyncEvalResultPtr async_eval_result = switch_cache_.get(conf);
  // Conf has been visited and set value.
  if (async_eval_result != nullptr) {
    auto tryResult = async_eval_result->TryGetResult(1);
    // has been inited,but not set value.
    if (tryResult == nullptr) {
      // Not ready...
      MS_LOG(DEBUG) << "graph_: " << AnalysisResultCacheMgr::GetThreadid() << ":GetData()->"
                    << AnalysisResultCacheMgr::GetThreadid() << ": " << conf->context()->func_graph()->ToString()
                    << "()";
      // notify spawn thread . It will be blocked.
      auto initAbs = std::make_shared<EvalResult>(std::make_shared<AbstractInit>(), nullptr);
      NotifyAsyncCaller(initAbs);
      MS_LOG(DEBUG) << "INFER: Recursive function " << conf->ToString() << "----trigger----"
                    << (local_caller_NodeConf ? local_caller_NodeConf->ToString() : "");
    }
    // Maybe blocked for waiting. AsyncEvalResult maybe null, if time out.
    auto result = async_eval_result->GetResult();
    if (result == nullptr) {
      result = std::make_shared<EvalResult>(std::make_shared<AbstractTimeOut>(), nullptr);
      MS_LOG(ERROR) << "AsyncEvalResult for NodeConfig " << conf->ToString() << " is nullptr, maybe timeout.";
    }
    return result;
  }
  return nullptr;
}
void AnalysisResultCacheMgr::SetSwitchValue(const AnfNodeConfigPtr &conf, const EvalResultPtr arg) {
  MS_EXCEPTION_IF_NULL(conf);
  if (arg == nullptr || arg->abstract() == nullptr) {
    MS_LOG(WARNING) << conf->ToString() << " value is nullptr";
  }
  std::lock_guard<std::recursive_mutex> lock(lock_);
  AsyncEvalResultPtr async_eval_result = switch_cache_.get(conf);
  if (async_eval_result == nullptr) {
    MS_LOG(EXCEPTION) << conf->ToString() << " Not key.";
    async_eval_result = std::make_shared<AsyncEvalResult>(nullptr, conf->ToString());
    async_eval_result->JoinResult(arg);
    switch_cache_.set(conf, async_eval_result);
  } else {
    auto ab1 = async_eval_result->TryGetResult();
    AbstractBasePtrList absList;
    if (ab1 != nullptr) {
      absList.push_back(arg->abstract());
      absList.push_back(ab1->abstract());
      // join two branches's result
      auto joined_spec = AbstractJoin(absList);
      MS_EXCEPTION_IF_NULL(joined_spec);
      MS_LOG(DEBUG) << "Multiple evaluators joined: " << joined_spec->ToString();
      auto joined_result = std::make_shared<EvalResult>(joined_spec, std::make_shared<AttrValueMap>());
      async_eval_result->JoinResult(joined_result);
      // save two branches's joinResult to cache.
      // SetValue(conf, joined_result);
      if (joined_result != ab1) {
        PushTodo(conf);
      }
    } else {
      async_eval_result->JoinResult(arg);
    }
  }
}
void AnalysisResultCacheMgr::Todo() {
  while (true) {
    AnfNodeConfigPtr conf;
    lock_.lock();
    if (!todo_.empty()) {
      conf = todo_.front();
    } else {
      lock_.unlock();
      break;
    }
    todo_.pop_front();
    lock_.unlock();
    if (!(*(GetValue(conf)->abstract()) == *(GetSwitchValue(conf)->abstract()))) {
      // recaculate
      MS_LOG(WARNING) << " Switch Value is not eq. "
                      << " switchCache: " << GetSwitchValue(conf)->abstract()->ToString()
                      << " globleCache: " << GetValue(conf)->abstract()->ToString() << "\t\tConf: " << conf->ToString();
    }
  }
}
void AnalysisResultCacheMgr::Wait() {
  while (true) {
    std::shared_future<EvalResultPtr> future;
    lock_.lock();
    if (!waiting_.empty()) {
      future = std::move(waiting_.front());
    } else {
      lock_.unlock();
      break;
    }
    waiting_.pop_front();
    lock_.unlock();
    future.wait();
  }
  Todo();
}

std::string ArgsToString(const AbstractBasePtrList &args_spec_list) {
  std::ostringstream buffer;
  buffer << "(";
  for (const auto &item : args_spec_list) {
    buffer << item->ToString() << " # ";
  }
  buffer << " )";
  return buffer.str();
}
}  // namespace abstract
}  // namespace mindspore
