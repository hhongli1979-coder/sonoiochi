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

#include "pipeline/jit/static_analysis/msresult.h"
#include "utils/symbolic.h"
#include "debug/common.h"
#include "pipeline/jit/base.h"
#include "utils/utils.h"

namespace mindspore {
namespace abstract {

MSResult::MSResult(MSResultPtr parent, const std::string &name, int type) : parent(parent), type(type), name(name) {
  if (parent != nullptr) {
    parent->IncrCount();
  }
  mergeCount = 0;
  branchCount = 0;
}

const EvalResultPtr MSResult::TryGetData() {
  std::lock_guard<std::mutex> alock(lock);
  return data;
};

const EvalResultPtr MSResult::GetData() {
  std::unique_lock<std::mutex> alock(lock);
  if (mergeCount > 0) {
    return data;
  }
  // std::cout << "wait for " << name << std::endl;
  if (type != 0) {
    // return wait;
    return nullptr;
  }
  MS_LOG(DEBUG) << "wating for data of " << name;
  auto now = std::chrono::system_clock::now();
  now += std::chrono::seconds(30);
  auto condition = conditionVar.wait_until(alock, now, [this] { return mergeCount > 0; });
  if (condition) {
    //MS_BEGINTRACE() << "graph_: " << this->firstSetter << ":TrigData()->"
                   // << AnalysisCacheMgr::GetInstance()->GetThreadid() << ":GetData()[style = dotted];";
    return data;
  }
  MS_LOG(ERROR) << "Get data of " << name << " is time out.";
  return nullptr;
}
std::string MSResult::ToString() {
  std::ostringstream buffer;
  std::lock_guard<std::mutex> alock(lock);
  buffer << (data == nullptr ? "NOT SET" : data->abstract()->ToString()) << " first setter:" << firstSetter
         << " last :" << lastSetter;
  return buffer.str();
}
void MSResult::MergeData(const EvalResultPtr &aData) {
  MS_EXCEPTION_IF_NULL(aData);
  std::lock_guard<std::mutex> alock(lock);
  lastSetter = AnalysisCacheMgr::GetInstance()->GetThreadid();
  if (data == nullptr) {
    firstSetter = lastSetter;
  }
  data = aData;
  ++mergeCount;
  conditionVar.notify_all();
  if (parent != nullptr) {
    parent->MergeData(data);
  }
}
void MSResult::IncrCount() {
  std::lock_guard<std::mutex> alock(lock);
  branchCount++;
}

void AnalysisCacheMgr::Clear() {
  py::gil_scoped_acquire pyGuard;
  cache.Clear();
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

void AnalysisCacheMgr::set_value(const AnfNodeConfigPtr &conf, const EvalResultPtr &arg) {
  MS_EXCEPTION_IF_NULL(arg);
  MS_EXCEPTION_IF_NULL(arg->abstract());
  if (arg->abstract()->isa<AbstractInit>()){
    MS_LOG(DEBUG) << conf->ToString()<< " = AbstractInit";
    return;
  }
  MSResultPtr msResult = cache.GetData(conf);
  if (msResult == nullptr) {
    msResult = std::make_shared<MSResult>(nullptr, conf->ToString());
    msResult->MergeData(arg);
    cache.SetData(conf, msResult);
  } else {
    msResult->MergeData(arg);
  }
  // Set intermediate abstract value.
  auto result = arg;
  if (IsIntermediateAbstract_(result->abstract())) {
    if (conf->node()->intermediate_abstract() == nullptr) {
      conf->node()->set_intermediate_abstract(result->abstract());
      MS_LOG(DEBUG) << "Set intermediate abstract: " << result->abstract()->ToString();
    } else {
      auto old_spec = conf->node()->intermediate_abstract();
      auto joined_spec = IntermediateJoin_(result->abstract(), old_spec);
      conf->node()->set_intermediate_abstract(joined_spec);
      MS_LOG(DEBUG) << "Set joined intermediate abstract:\nold_spec:\t\t" << old_spec->ToString() << "\nnew_spec:\t\t"
                    << result->abstract()->ToString() << "\njoined_spec:\t"
                    << (joined_spec != nullptr ? joined_spec->ToString() : "nullptr");
    }
  }
  return;
}
void AnalysisCacheMgr::InitData(const AnfNodeConfigPtr &conf, const MSResultPtr &parent) {
  MSResultPtr msResult = cache.GetData(conf);
  if (msResult == nullptr) {
    msResult = std::make_shared<MSResult>(parent, conf->ToString());
    cache.SetData(conf, msResult);
  }
}
void AnalysisCacheMgr::InitData(const AnfNodeConfigPtr &conf, const EvalResultPtr &data) {
  MSResultPtr msResult = cache.GetData(conf);
  if (msResult == nullptr) {
    msResult = std::make_shared<MSResult>(nullptr, conf->ToString());
    msResult->MergeData(data);
    cache.SetData(conf, msResult);
  }
}
MSResultPtr AnalysisCacheMgr::GetData(const AnfNodeConfigPtr &conf) { return cache.GetData(conf); }
EvalResultPtr AnalysisCacheMgr::GetValue(const AnfNodeConfigPtr &conf) {
  MSResultPtr msResult = cache.GetData(conf);
  if (msResult != nullptr) {
    return msResult->GetData();
  }
  return nullptr;
}
AnalysisCacheMgr *AnalysisCacheMgr::GetInstance() {
  static AnalysisCacheMgr instance;
  return &instance;
}

void AnalysisCacheMgr::DumpCache(const std::string &filename) {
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
  auto &resultMap = cache.GetCache();
  for (auto item : resultMap) {
    fout << item.first->ToString() << "----value-----" << item.second->ToString() << std::endl;
  }
  fout.close();
  // set file mode to read only by user
  ChangeFileMode(realpath.value(), S_IRUSR);
}
AnalysisCacheMgr::~AnalysisCacheMgr() {}
AnalysisCacheMgr::AnalysisCacheMgr() {}

thread_local static std::string local_threadid = "main";
void AnalysisCacheMgr::updateCaller(const std::string &caller) {
  std::ostringstream buffer;
  buffer << caller << "." << std::this_thread::get_id();
  local_threadid = buffer.str();
};
std::string AnalysisCacheMgr::GetThreadid() { return local_threadid; }

void AnalysisCacheMgr::PushTowait(std::future<void> &&future) {
  std::lock_guard<std::recursive_mutex> alock(lock);
  waiting.push_back(std::move(future));
}
void AnalysisCacheMgr::Wait() {
  while (true) {
    std::shared_future<void> future;
    lock.lock();
    if (!waiting.empty()) {
      future = std::move(waiting.front());
    } else {
      lock.unlock();
      return;
    }
    waiting.erase(waiting.begin());
    lock.unlock();
    future.wait();
  }
}

std::string ArgsToString(const AbstractBasePtrList &args_spec_list) {
  std::ostringstream buffer;
  buffer << "(";
  for (auto item : args_spec_list) {
    buffer << item->ToString() << " # ";
  }
  buffer << " )";
  return buffer.str();
}

}  // namespace abstract
}  // namespace mindspore