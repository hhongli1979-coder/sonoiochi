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

#include "actor/actor.h"
#include "actor/actormgr.h"
#include "actor/actorpolicy.h"

namespace mindspore {

void ActorPolicy::SetRunningStatus(bool startRun) {
  this->start = startRun;
  Notify();
}

SingleThread::SingleThread() {}
SingleThread::~SingleThread() {}

void SingleThread::Terminate(const ActorBase *actor) {
  std::string actorName = actor->GetAID().Name();
  MS_LOG(DEBUG) << "ACTOR SingleThread received terminate message, v=" << actorName.c_str();
  // remove actor from actorMgr
  ActorMgr::GetActorMgrRef()->RemoveActor(actorName);
}

int SingleThread::EnqueMessage(std::unique_ptr<MessageBase> &&msg) {
  int result;
  {
    std::lock_guard<std::mutex> lock(mailboxLock);
    enqueMailbox->push_back(std::move(msg));
    result = ++msgCount;
  }

  // Notify when the count of message  is from  empty to one.
  if (start && result == 1) {
    conditionVar.notify_one();
  }

  return result;
}
void SingleThread::Notify() {
  if (start && msgCount > 0) {
    conditionVar.notify_one();
  }
}

std::list<std::unique_ptr<MessageBase>> *SingleThread::GetMsgs() {
  std::list<std::unique_ptr<MessageBase>> *result;
  std::unique_lock<std::mutex> lock(mailboxLock);
  conditionVar.wait(lock, [this] { return (!this->enqueMailbox->empty()); });
  SwapMailbox();

  // REF_PRIVATE_MEMBER
  result = dequeMailbox;

  return result;
}

SharedThread::SharedThread(const std::shared_ptr<ActorBase> &aActor) : actor(aActor) {}
SharedThread::~SharedThread() {}

void SharedThread::Terminate(const ActorBase *aActor) {
  std::string actorName = aActor->GetAID().Name();
  MS_LOG(DEBUG) << "ACTOR ShardedThread received terminate message,v=" << actorName.c_str();

  mailboxLock.lock();
  terminated = true;
  this->actor = nullptr;
  mailboxLock.unlock();

  // remove actor from actorMgr
  ActorMgr::GetActorMgrRef()->RemoveActor(actorName);
}

int SharedThread::EnqueMessage(std::unique_ptr<MessageBase> &&msg) {
  mailboxLock.lock();
  enqueMailbox->push_back(std::move(msg));
  mailboxLock.unlock();

  // true : The actor is running. else  the actor will  be  ready to run.
  if (start && (ready == false) && (terminated == false)) {
    ActorMgr::GetActorMgrRef()->SetActorReady(actor);
  }
  return ++msgCount;
}

void SharedThread::Notify() {
  if (start && ready == false && terminated == false && msgCount > 0) {
    ActorMgr::GetActorMgrRef()->SetActorReady(actor);
  }
}

std::list<std::unique_ptr<MessageBase>> *SharedThread::GetMsgs() {
  std::list<std::unique_ptr<MessageBase>> *result;
  mailboxLock.lock();

  if (enqueMailbox->empty()) {
    result = nullptr;
  } else {
    SwapMailbox();
    result = dequeMailbox;
  }

  mailboxLock.unlock();

  return result;
}

SharedWithHQue::SharedWithHQue(const std::shared_ptr<ActorBase> &aActor) : actor(aActor) {
  takeAllMsgsEachLoop = false;
  msgQue.Init(MAX_MSG_QUE_SIZE);
}
SharedWithHQue::~SharedWithHQue() { msgQue.Clean(); }

void SharedWithHQue::Terminate(const ActorBase *aActor) {
  std::string actorName = aActor->GetAID().Name();
  MS_LOG(DEBUG) << "ACTOR SharedWithHQue received terminate message,v=" << actorName.c_str();
  // remove actor from actorMgr
  ActorMgr::GetActorMgrRef()->RemoveActor(actorName);

  this->actor = nullptr;
  terminated = true;
}

int SharedWithHQue::EnqueMessage(std::unique_ptr<MessageBase> &&msg) {
  MessageBase *msgPtr = msg.release();
  while (!msgQue.Enqueue(msgPtr)) {
  }

  int cnt = ++msgCount;

  // true : The actor is running. else  the actor will  be  ready to run.
  if (start && (ready == false) && (terminated == false)) {
    ActorMgr::GetActorMgrRef()->SetActorReady(actor);
  }
  return cnt;
}

void SharedWithHQue::Notify() {
  if (start && ready == false && terminated == false && msgCount > 0) {
    ActorMgr::GetActorMgrRef()->SetActorReady(actor);
  }
}

std::unique_ptr<MessageBase> SharedWithHQue::GetMsg() {
  std::unique_ptr<MessageBase> msg(msgQue.Dequeue());
  return msg;
}

};  // end of namespace mindspore
