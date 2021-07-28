/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: event loop
 * Author: z00184065
 * Create: 2019-2-18
 */

#include <atomic>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include "securec/include/securec.h"
#include <csignal>
#include <unistd.h>

#include "actor/log.h"
#include "evloop/evloop.h"

namespace mindspore {

int EventLoopRun(EvLoop *evloop, int timeout) {
  int nevent = 0;
  struct epoll_event *events = nullptr;

  (void)sem_post(&evloop->semId);

  size_t size = sizeof(struct epoll_event) * EPOLL_EVENTS_SIZE;
  events = (struct epoll_event *)malloc(size);
  if (events == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "malloc events fail");
    return MINDRT_ERROR;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(events, size, 0, size);

  while (!evloop->stopLoop) {
    /* free deleted event handlers */
    evloop->EventFreeDelEvents();

    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "timeout:%d,epoll_fd:%d", timeout,
    //                  evloop->efd);
    nevent = epoll_wait(evloop->efd, events, EPOLL_EVENTS_SIZE, timeout);
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "nevent:%d,epoll_fd:%d", nevent,
    //                  evloop->efd);
    if (nevent < 0) {
      if (errno != EINTR) {
        //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
        //                      "epoll_wait failed]epoll_fd:%d,errno:%d", evloop->efd, errno);
        free(events);
        return MINDRT_ERROR;
      } else {
        continue;
      }
    } else if (nevent > 0) {
      /* save the epoll modify in "stop" while dispatching handlers */
      evloop->HandleEvent(events, nevent);
    } else {
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "epoll_wait failed]epoll_fd:%d,ret:0,errno:%d", evloop->efd, errno);
      evloop->stopLoop = 1;
    }

    if (evloop->stopLoop) {
      /* free deleted event handlers */
      evloop->EventFreeDelEvents();
    }
  }
  evloop->stopLoop = 0;
  // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "event epoll loop run end");
  free(events);
  return MINDRT_OK;
}

void *EvloopRun(void *arg) {
  if (arg == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "arg is null");
  } else {
    (void)EventLoopRun((EvLoop *)arg, -1);
  }
  return nullptr;
}

void QueueReadyCallback(int fd, uint32_t events, void *arg) {
  EvLoop *evloop = (EvLoop *)arg;
  if (evloop == nullptr) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "evloop is null]fd:%d,events:%u",
    //    fd,
    //                  events);
    return;
  }

  uint64_t count;
  if (read(evloop->queueEventfd, &count, sizeof(count)) == sizeof(count)) {
    // take out functions from the queue
    std::queue<std::function<void()>> q;

    evloop->queueMutex.lock();
    evloop->queue.swap(q);
    evloop->queueMutex.unlock();

    // invoke functions in the queue
    while (!q.empty()) {
      q.front()();
      q.pop();
    }
  }
}

void EvLoop::CleanUp() {
  if (queueEventfd != -1) {
    close(queueEventfd);
    queueEventfd = -1;
  }

  if (efd != -1) {
    close(efd);
    efd = -1;
  }
}

int EvLoop::AddFuncToEvLoop(std::function<void()> &&func) {
  // put func to the queue
  queueMutex.lock();
  queue.emplace(std::move(func));
  // return the queque size to send's caller.
  int result = queue.size();
  queueMutex.unlock();

  if (result == 1) {
    // wakeup event loop
    uint64_t one = 1;
    if (write(queueEventfd, &one, sizeof(one)) != sizeof(one)) {
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                    "fail to write queueEventfd]fd:%d,errno:%d", queueEventfd, errno);
    }
  }

  return result;
}

bool EvLoop::Init(const std::string &threadName) {
  int retval = EventLoopCreate();
  if (retval != MINDRT_OK) {
    return false;
  }
  (void)sem_init(&semId, 0, 0);

  if (pthread_create(&loopThread, nullptr, EvloopRun, (void *)this) != 0) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "pthread_create fail");
    Finish();
    return false;
  }
  // wait EvloopRun
  (void)sem_wait(&semId);
#if __GLIBC__ >= 2 && __GLIBC_MINOR__ >= 12
  std::string name = threadName;
  if (name.empty()) {
    name = "EventLoopThread";
  }
  retval = pthread_setname_np(loopThread, name.c_str());
  if (retval != 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "set pthread name fail]%s",
    //                        "name:%s,retval:%d", name.c_str(), retval);
  } else {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "set pthread name success]%s",
    //                        "name:%s,loopThread:%lu", name.c_str(), loopThread);
  }
#endif

  return true;
}

void EvLoop::Finish() {
  if (loopThread) {
    void *threadResult = nullptr;
    StopEventLoop();
    int ret = pthread_join(loopThread, &threadResult);
    if (ret != 0) {
      // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "pthread_join loopThread fail");
    }
    loopThread = 0;
  }
  EventLoopDestroy();

  // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "stop loop succ");
}

EvLoop::~EvLoop() {
  try {
    Finish();
  } catch (...) {
  }
}

void EvLoop::DeleteEvent(int fd) {
  auto iter = events.find(fd);
  if (iter == events.end()) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "not found event]fd:%d", fd);
    return;
  }
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "erase event]fd:%d", fd);
  EventData *eventData = iter->second;
  if (eventData != nullptr) {
    delete eventData;
  }
  events.erase(fd);
}

EventData *EvLoop::FindEvent(int fd) {
  auto iter = events.find(fd);
  if (iter == events.end()) {
    return nullptr;
  }

  return iter->second;
}
void EvLoop::AddEvent(EventData *eventData) {
  if (!eventData) {
    return;
  }
  DeleteEvent(eventData->fd);
  events.emplace(eventData->fd, eventData);
}

int EvLoop::EventLoopCreate(void) {
  int retval;

  stopLoop = 0;
  efd = epoll_create(EPOLL_SIZE);
  if (efd == -1) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "epoll_create fail]errno:%d", errno);
    CleanUp();
    return MINDRT_ERROR;
  }

  // create eventfd
  queueEventfd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (queueEventfd == -1) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "eventfd fail]errno:%d", errno);
    CleanUp();
    return MINDRT_ERROR;
  }

  retval = AddFdEvent(queueEventfd, EPOLLIN | EPOLLHUP | EPOLLERR, QueueReadyCallback, (void *)this);
  if (retval != MINDRT_OK) {
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "add queue event
    //    fail]queueEventfd:%d",
    //                  queueEventfd);
    CleanUp();
    return MINDRT_ERROR;
  }

  return MINDRT_OK;
}

int EvLoop::AddFdEvent(int fd, uint32_t tEvents, EventHandler handler, void *data) {
  struct epoll_event ev;
  EventData *evdata = nullptr;
  int ret;

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(&ev, sizeof(ev), 0, sizeof(ev));

  ev.events = tEvents;

  evdata = new (std::nothrow) EventData();
  if (evdata == nullptr) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "malloc eventData
    //    fail]fd:%d,epollfd:%d",
    //                  fd, efd);
    return MINDRT_ERROR;
  }

  evdata->data = data;
  evdata->handler = handler;
  evdata->fd = fd;

  eventsLock.lock();
  AddEvent(evdata);
  eventsLock.unlock();

  ev.data.ptr = evdata;
  // ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "epoll add]fd:%d,epollfd:%d", fd, efd);
  ret = epoll_ctl(efd, EPOLL_CTL_ADD, fd, &ev);
  if (ret) {
    eventsLock.lock();
    DeleteEvent(fd);
    eventsLock.unlock();

    if (errno != EEXIST) {
      //      ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "epoll add fail]fd:%d,epollfd:%d,errno:%d", fd, efd, errno);
    } else {
      //      ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "epoll add already exists]fd:%d,epollfd:%d,errno:%d", fd, efd, errno);
    }
    return MINDRT_ERROR;
  }

  return MINDRT_OK;
}

int EvLoop::DelFdEvent(int fd) {
  EventData *tev = nullptr;
  struct epoll_event ev;
  int ret;

  eventsLock.lock();
  tev = FindEvent(fd);
  if (tev == nullptr) {
    eventsLock.unlock();
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "event search
    //    fail]fd:%d,epollfd:%d", fd,
    //                  efd);
    return MINDRT_ERROR;
  }
  events.erase(tev->fd);

  // Don't delete tev immediately, let's push it into deletedEvents, before next epoll_wait,we will free
  // all events in deletedEvents.
  AddDeletedEvents(tev);

  eventsLock.unlock();

  //  ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "epoll ctl delete]fd:%d,epollfd:%d",
  //  fd,
  //                efd);
  ev.events = 0;
  ev.data.ptr = tev;
  ret = epoll_ctl(efd, EPOLL_CTL_DEL, fd, &ev);
  if (ret < 0) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "epoll ctl delete fail]fd:%d,epollfd:%d,errno:%d", fd, efd, errno);
    return MINDRT_ERROR;
  }

  return MINDRT_OK;
}

int EvLoop::ModifyFdEvent(int fd, uint32_t tEvents) {
  struct epoll_event ev;
  EventData *tev = nullptr;
  int ret;

  tev = FindEvent(fd);
  if (tev == nullptr) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "event lookup
    //    fail]fd:%d,events:%u", fd,
    //                  tEvents);
    return MINDRT_ERROR;
  }

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(&ev, sizeof(ev), 0, sizeof(ev));

  ev.events = tEvents;
  ev.data.ptr = tev;

  //  ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "epoll modify]fd:%d,events:%u", fd,
  //                tEvents);
  ret = epoll_ctl(efd, EPOLL_CTL_MOD, fd, &ev);
  if (ret != 0) {
    //    ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "epoll modify fail]fd:%d,events:%u,errno:%d", fd, tEvents, errno);
    return MINDRT_ERROR;
  }

  return MINDRT_OK;
}

void EvLoop::AddDeletedEvents(EventData *eventData) {
  // caller need check eventData is not nullptr
  std::list<EventData *> deleteEventList;

  // if fd not found, push eventData into deletedEvents[fd]
  std::map<int, std::list<EventData *>>::iterator fdIter = deletedEvents.find(eventData->fd);
  if (fdIter == deletedEvents.end()) {
    deletedEvents[eventData->fd].push_back(eventData);
    return;
  }

  // if fd found, check if same eventData ptr exists
  deleteEventList = fdIter->second;
  std::list<EventData *>::iterator eventIter = deleteEventList.begin();
  bool found = false;
  while (eventIter != deleteEventList.end()) {
    if (*eventIter == eventData) {
      //      ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                    "fd has been deleted before]fd:%d,efd:%d", eventData->fd, efd);
      found = true;
      break;
    }
    ++eventIter;
  }

  // if found same eventData ptr, do nothing
  if (found) {
    return;
  }

  deletedEvents[eventData->fd].push_back(eventData);

  return;
}

void EvLoop::EventFreeDelEvents() {
  std::map<int, std::list<EventData *>>::iterator fdIter = deletedEvents.begin();
  while (fdIter != deletedEvents.end()) {
    std::list<EventData *> deleteEventList = fdIter->second;
    std::list<EventData *>::iterator eventIter = deleteEventList.begin();
    while (eventIter != deleteEventList.end()) {
      EventData *deleteEv = *eventIter;
      delete deleteEv;
      deleteEv = nullptr;
      ++eventIter;
    }
    deletedEvents.erase(fdIter++);
  }
  deletedEvents.clear();
}

int EvLoop::FindDeletedEvent(const EventData *tev) {
  std::map<int, std::list<EventData *>>::iterator fdIter = deletedEvents.find(tev->fd);
  if (fdIter == deletedEvents.end()) {
    return 0;
  }

  std::list<EventData *> deleteEventList = fdIter->second;
  std::list<EventData *>::iterator eventIter = deleteEventList.begin();
  while (eventIter != deleteEventList.end()) {
    if (*eventIter == tev) {
      return 1;
    }
    ++eventIter;
  }
  return 0;
}

void EvLoop::HandleEvent(const struct epoll_event *tEvents, int nevent) {
  int i;
  int found;
  EventData *tev = nullptr;

  for (i = 0; i < nevent; i++) {
    tev = reinterpret_cast<EventData *>(tEvents[i].data.ptr);
    if (tev != nullptr) {
      found = FindDeletedEvent(tev);
      if (found) {
        //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
        //                      "fd has been deleted from epoll]fd:%d,efd:%d", tev->fd, efd);
        continue;
      }

      tev->handler(tev->fd, tEvents[i].events, tev->data);
    }
  }
}

void EvLoop::StopEventLoop() {
  if (stopLoop == 1) {
    return;
  }

  stopLoop = 1;

  uint64_t one = 1;
  if (write(queueEventfd, &one, sizeof(one)) != sizeof(one)) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "fail to write queueEventfd]fd:%d,errno:%d", queueEventfd, errno);
  }
  return;
}

void EvLoop::EventLoopDestroy() {
  /* free deleted event handlers */
  EventFreeDelEvents();
  if (efd > 0) {
    if (queueEventfd > 0) {
      (void)DelFdEvent(queueEventfd);
      close(queueEventfd);
      queueEventfd = -1;
    }

    close(efd);
    efd = -1;
  }
}

}  // namespace mindspore
