/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: definen of reap a sub process
 * Author: w00307748
 * Create: 2019-2-14
 */

#ifndef __LITEBUS_EXEC_REAP_HPP__
#define __LITEBUS_EXEC_REAP_HPP__

#include "async/future.h"
#include "async/try.h"
#include <map>
#include <unordered_map>
namespace mindspore {
class ReaperActor : public ActorBase {
 public:
  ReaperActor(const std::string &name)
      : ActorBase(name){
          // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "ReaperActor Created.");
        };
  void ReapStatus(bool withTimer = true);
  ~ReaperActor();

 protected:
  virtual void Finalize() override;
};

Future<Option<int>> ReapInActor(pid_t pid);

}  // namespace mindspore

#endif
