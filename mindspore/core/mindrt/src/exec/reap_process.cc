/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: implement of reap a sub process
 * Author: w00307748
 * Create: 2019-2-14
 */

#include "exec/reap_process.h"
#include <sys/wait.h>
#include <sys/types.h>
#include <set>
#include "async/asyncafter.h"
#include "mindrt.hpp"

namespace mindspore {
static const int REAP_INTERVAL = 200;

static const std::string REAPER_ACTOR_NAME = "ProcessReaperActor";

std::unordered_multimap<pid_t, std::shared_ptr<Promise<Option<int>>>> g_promises;

static std::mutex g_promisesLock;

std::atomic_bool g_reapActor(false);

// current asyncafter timer is running?
bool g_reaping = false;

AID g_reaperAID;

void WaitReapStatus();

namespace reapinternal {

// pid exist?
inline bool PidExist(pid_t pid) { return (::kill(pid, 0) == 0 || errno == EPERM); }

// os wait pid
inline pid_t OSWaitPid(pid_t pid, int *status, int options) { return (::waitpid(pid, status, options)); }
}  // namespace reapinternal

// get subprocess and write subprocess's status to promise
void NotifyPromise(pid_t pid, int result, int status) {
  g_promisesLock.lock();
  // no pid found then return
  if (g_promises.find(pid) == g_promises.end()) {
    g_promisesLock.unlock();
    //        ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Map has no pid:%lld",
    //                      (long long)pid);
    return;
  }

  auto itRange = g_promises.equal_range(pid);
  // to iterator pid in map
  for (auto it = itRange.first; it != itRange.second; ++it) {
    // notify reaped
    if (result > 0) {
      //            ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Notify
      //            pid:%lld,status:%d",
      //                          (long long)pid, status);
      it->second->SetValue(Option<int>(status));
      // notify not exist
    } else if (result == 0) {
      //            ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Notify pid none:%lld",
      //                          (long long)pid);
      it->second->SetFailed(0);
      // notify failed
    } else {
      //            ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Notify pid error:%lld",
      //                          (long long)pid);
      it->second->SetFailed(result);
    }
  }
  // remove pid from map finally
  (void)g_promises.erase(pid);
  g_promisesLock.unlock();
  return;
}

ReaperActor::~ReaperActor() {}

void ReaperActor::Finalize() {
  ReapStatus(false);
  g_promisesLock.lock();
  g_reapActor.store(false);
  g_reaping = false;
  // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "ReapActor Finalize");
  // to iterator pid in map
  for (auto it = g_promises.begin(); it != g_promises.end(); ++it) {
    // notify reaped
    it->second->SetValue(Option<int>(0));
  }
  g_promisesLock.unlock();
}

void ReaperActor::ReapStatus(bool withTimer) {
  g_promisesLock.lock();

  std::set<pid_t> keySet;
  for (auto it = g_promises.begin(); it != g_promises.end(); ++it) {
    (void)keySet.insert(it->first);
  }
  g_promisesLock.unlock();
  // to loop all promise in map and find waitpid status
  for (auto keyIt = keySet.begin(); keyIt != keySet.end(); ++keyIt) {
    int status;
    pid_t childPid = 0;
    pid_t pid = *keyIt;
    // need to reap, involk os waitpid and get result
    childPid = reapinternal::OSWaitPid(pid, &status, WNOHANG);
    if (childPid > 0) {
      // We have reaped a sub process, wait and get status. notify status to
      // promise
      // unsigned int st = (unsigned int)status;
      //            ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                          "Reap success, pid :%lld,status:%d,Wstatus:%d", (long long)pid, status,
      //                          WEXITSTATUS(st));
      NotifyPromise(pid, childPid, status);
    } else {
      // pid still exist, need to reap again
      if (!reapinternal::PidExist(pid)) {
        // pid not exist, notify pid already exit
        //                ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
        //                              "Reap pid not exist, result childpid:%lld,pid:%lld", (long long)childPid,
        //                              (long long)pid);
        // notify none to promise
        NotifyPromise(pid, 0, 0);
      }
    }
  }

  // if promises still has then wait for next time reap
  g_promisesLock.lock();
  if (g_promises.size() > 0) {
    // if with timer, need to reap next time
    if (withTimer) {
      (void)AsyncAfter(REAP_INTERVAL, g_reaperAID, &ReaperActor::ReapStatus, withTimer);
    }
  } else {
    // reap finshied, set the reapping flag to false;
    g_reaping = false;
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "All process reap finished.");
  }
  g_promisesLock.unlock();
  return;
};

// reap a pid with the new  thread(if all reap on one thread)
Future<Option<int>> ReapInActor(pid_t pid) {
  // if pid exist then continue to reap
  if (reapinternal::PidExist(pid)) {
    //        ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Reap PID exist: %lld",
    //                      (long long)pid);
    std::shared_ptr<Promise<Option<int>>> promiseReaper(new (std::nothrow) Promise<Option<int>>());
    //  BUS_OOM_EXIT(promiseReaper);
    Future<Option<int>> future = promiseReaper->GetFuture();
    g_promisesLock.lock();
    std::pair<pid_t, std::shared_ptr<Promise<Option<int>>>> promisePair(pid, promiseReaper);
    (void)g_promises.insert(promisePair);
    // create a actor to reap specify pid
    // only this is the firsttime reap/or all reap has been finished, then create a new thread
    if (!g_reapActor.load()) {
      g_reapActor.store(true);
      g_reaperAID = Spawn(std::make_shared<ReaperActor>(REAPER_ACTOR_NAME));
      //      ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Create an actor to reap
      //      pid:%lld",
      //                    (long long)pid);
    }
    if (!g_reaping) {
      g_reaping = true;
      Async(g_reaperAID, &ReaperActor::ReapStatus, true);
      //      ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Continue to reap pid:%lld",
      //                    (long long)pid);
    }
    g_promisesLock.unlock();
    return future;
  } else {
    // if a pid not exist then log and return;
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "PID not exist:%lld", (long long)pid);
    return Future<Option<int>>(Option<int>(MindrtNone()));
  }
}

}  // namespace mindspore
