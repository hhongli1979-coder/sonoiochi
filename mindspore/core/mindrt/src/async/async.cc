/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: Async
 * Author: L00435391
 * Create: 2019-2-28
 */

#include "async/async.h"
#include "actor/actormgr.h"

namespace mindspore {

// class MessageAsync : public MessageBase {
// public:
//    explicit MessageAsync(std::unique_ptr<MessageHandler> h)
//        : MessageBase("Async", Type::KASYNC), handler(std::move(h))
//    {
//    }
//
//    ~MessageAsync() override
//    {
//    }
//
//    void Run(ActorBase *actor) override
//    {
//        (*handler)(actor);
//    }
//
// private:
//    std::unique_ptr<MessageHandler> handler;
//};

void Async(const AID &aid, std::unique_ptr<std::function<void(ActorBase *)>> handler) {
  std::unique_ptr<MessageAsync> msg(new (std::nothrow) MessageAsync(*(std::move(handler))));
  // BUS_OOM_EXIT(msg);
  (void)ActorMgr::GetActorMgrRef()->Send(aid, std::move(msg));
}
}  // namespace mindspore
