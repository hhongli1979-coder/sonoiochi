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

#include <atomic>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/eventfd.h>
#include <sys/socket.h>

#include <securec.h>
#include <csignal>
#include <unistd.h>

#include "actor/log.h"
#include "distributed/rpc/tcp/constants.h"
#include "distributed/rpc/tcp/event_loop.h"

namespace mindspore {
namespace distributed {
namespace rpc {

int EventLoopRun(EventLoop *evloop, int timeout) {
  int nevent = 0;
  struct epoll_event *events = nullptr;
  (void)sem_post(&evloop->sem_id_);

  size_t size = sizeof(struct epoll_event) * EPOLL_EVENTS_SIZE;
  events = (struct epoll_event *)malloc(size);
  if (events == nullptr) {
    MS_LOG(ERROR) << "malloc events fail";
    return BUS_ERROR;
  }
  (void)memset_s(events, size, 0, size);

  while (!evloop->is_stop_) {
    /* free deleted event handlers */
    evloop->RemoveDeletedEvents();
    nevent = epoll_wait(evloop->epoll_fd_, events, EPOLL_EVENTS_SIZE, timeout);

    if (nevent < 0) {
      if (errno != EINTR) {
        MS_LOG(ERROR) << "epoll_wait failed epoll_fd_:" << evloop->epoll_fd_ << ",errno:" << errno;
        free(events);
        return BUS_ERROR;

      } else {
        continue;
      }

    } else if (nevent > 0) {
      /* save the epoll modify in "stop" while dispatching handlers */
      evloop->HandleEvent(events, nevent);

    } else {
      MS_LOG(ERROR) << "epoll_wait failed epoll_fd_:" << evloop->epoll_fd_ << ",ret:0,errno:" << errno;
      evloop->is_stop_ = true;
    }

    if (evloop->is_stop_) {
      /* free deleted event handlers */
      evloop->RemoveDeletedEvents();
    }
  }
  evloop->is_stop_ = false;
  MS_LOG(INFO) << "event epoll loop run end";
  free(events);

  return BUS_OK;
}

void *EvloopRun(void *arg) {
  if (arg == nullptr) {
    MS_LOG(ERROR) << "arg is null";
  } else {
    (void)EventLoopRun((EventLoop *)arg, -1);
  }
  return nullptr;
}

void QueueReadyCallback(int fd, uint32_t events, void *arg) {
  EventLoop *evloop = (EventLoop *)arg;
  if (evloop == nullptr) {
    MS_LOG(ERROR) << "evloop is null fd:" << fd << ",events:" << events;
    return;
  }
  uint64_t count;
  if (read(evloop->task_queue__event_fd_, &count, sizeof(count)) == sizeof(count)) {
    // take out functions from the queue
    std::queue<std::function<void()>> q;

    evloop->task_queue__mutex_.lock();
    evloop->task_queue_.swap(q);
    evloop->task_queue__mutex_.unlock();

    // invoke functions in the queue
    while (!q.empty()) {
      q.front()();
      q.pop();
    }  // while
  }    // if
}

void EventLoop::ReleaseResource() {
  if (task_queue__event_fd_ != -1) {
    close(task_queue__event_fd_);
    task_queue__event_fd_ = -1;
  }
  if (epoll_fd_ != -1) {
    close(epoll_fd_);
    epoll_fd_ = -1;
  }
}

int EventLoop::AddTask(std::function<void()> &&task) {
  // put func to the queue
  task_queue__mutex_.lock();
  task_queue_.emplace(std::move(task));

  // return the queque size to send's caller.
  int result = task_queue_.size();
  task_queue__mutex_.unlock();

  if (result == 1) {
    // wakeup event loop
    uint64_t one = 1;
    if (write(task_queue__event_fd_, &one, sizeof(one)) != sizeof(one)) {
      MS_LOG(WARNING) << "fail to write queue Event fd: " << task_queue__event_fd_ << ",errno:" << errno;
    }
  }
  return result;
}

bool EventLoop::Initialize(const std::string &threadName) {
  int retval = InitResource();
  if (retval != BUS_OK) {
    return false;
  }
  (void)sem_init(&sem_id_, 0, 0);

  if (pthread_create(&loop_thread_, nullptr, EvloopRun, (void *)this) != 0) {
    MS_LOG(ERROR) << "pthread_create fail";
    Finalize();
    return false;
  }

  // wait EvloopRun
  (void)sem_wait(&sem_id_);
#if __GLIBC__ >= 2 && __GLIBC_MINOR__ >= 12
  std::string name = threadName;

  if (name.empty()) {
    name = "EventLoopThread";
  }
  retval = pthread_setname_np(loop_thread_, name.c_str());

  if (retval != 0) {
    MS_LOG(INFO) << "set pthread name fail name:" << name.c_str() << ",retval:" << retval;
  } else {
    MS_LOG(INFO) << "set pthread name success name:" << name.c_str() << ",loop_thread_:" << loop_thread_;
  }
#endif

  return true;
}

void EventLoop::Finalize() {
  if (loop_thread_) {
    void *threadResult = nullptr;
    Stop();

    int ret = pthread_join(loop_thread_, &threadResult);
    if (ret != 0) {
      MS_LOG(INFO) << "pthread_join loop_thread_ fail";
    }
    loop_thread_ = 0;
  }

  RemoveDeletedEvents();
  ReleaseResource();
  MS_LOG(INFO) << "stop loop succ";
}

EventLoop::~EventLoop() {
  try {
    Finalize();
  } catch (...) {
  }
}

void EventLoop::DeleteEvent(int fd) {
  auto iter = events_.find(fd);
  if (iter == events_.end()) {
    MS_LOG(INFO) << "not found event fd:" << fd;
    return;
  }

  Event *eventData = iter->second;
  if (eventData != nullptr) {
    delete eventData;
  }
  events_.erase(fd);
}

Event *EventLoop::FindEvent(int fd) {
  auto iter = events_.find(fd);
  if (iter == events_.end()) {
    return nullptr;
  }
  return iter->second;
}

int EventLoop::InitResource() {
  int retval = 0;
  is_stop_ = false;
  epoll_fd_ = epoll_create(EPOLL_SIZE);

  if (epoll_fd_ == -1) {
    MS_LOG(ERROR) << "epoll_create fail errno:" << errno;
    ReleaseResource();
    return BUS_ERROR;
  }

  // create eventfd
  task_queue__event_fd_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (task_queue__event_fd_ == -1) {
    MS_LOG(ERROR) << "eventfd fail errno:" << errno;
    ReleaseResource();
    return BUS_ERROR;
  }

  retval = SetEventHandler(task_queue__event_fd_, EPOLLIN | EPOLLHUP | EPOLLERR, QueueReadyCallback, (void *)this);
  if (retval != BUS_OK) {
    MS_LOG(ERROR) << "add queue event fail task_queue__event_fd_:" << task_queue__event_fd_;
    ReleaseResource();
    return BUS_ERROR;
  }
  return BUS_OK;
}

int EventLoop::SetEventHandler(int fd, uint32_t events, EventHandler handler, void *data) {
  struct epoll_event ev;
  Event *evdata = nullptr;
  int ret = 0;

  (void)memset_s(&ev, sizeof(ev), 0, sizeof(ev));
  ev.events = events;

  evdata = new (std::nothrow) Event();
  if (evdata == nullptr) {
    MS_LOG(ERROR) << "malloc eventData fail fd:" << fd << ",epollfd:" << epoll_fd_;
    return BUS_ERROR;
  }

  evdata->data = data;
  evdata->handler = handler;
  evdata->fd = fd;

  event_lock_.lock();
  AddEvent(evdata);
  event_lock_.unlock();

  ev.data.ptr = evdata;
  ret = epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev);
  if (ret) {
    event_lock_.lock();
    DeleteEvent(fd);
    event_lock_.unlock();

    if (errno != EEXIST) {
      MS_LOG(ERROR) << "epoll add fail fd:" << fd << ",epollfd:" << epoll_fd_ << ",errno:" << errno;
    } else {
      MS_LOG(ERROR) << "epoll add already exists fd:" << fd << ",epollfd:" << epoll_fd_ << ",errno:" << errno;
    }
    return BUS_ERROR;
  }
  return BUS_OK;
}

void EventLoop::AddEvent(Event *event) {
  if (!event) {
    return;
  }
  DeleteEvent(event->fd);
  events_.emplace(event->fd, event);
}

int EventLoop::DeleteEpollEvent(int fd) {
  Event *tev = nullptr;
  struct epoll_event ev;
  int ret = 0;

  event_lock_.lock();
  tev = FindEvent(fd);
  if (tev == nullptr) {
    event_lock_.unlock();
    return BUS_ERROR;
  }
  events_.erase(tev->fd);

  // Don't delete tev immediately, let's push it into deleted_events_, before next epoll_wait,we will free
  // all events in deleted_events_.
  AddDeletedEvent(tev);

  event_lock_.unlock();
  ev.events = 0;
  ev.data.ptr = tev;

  ret = epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, &ev);
  if (ret < 0) {
    MS_LOG(ERROR) << "epoll ctl delete fail fd:" << fd << ",epollfd:" << epoll_fd_ << ",errno:" << errno;
    return BUS_ERROR;
  }
  return BUS_OK;
}

int EventLoop::UpdateEpollEvent(int fd, uint32_t events) {
  struct epoll_event ev;
  Event *tev = nullptr;
  int ret;

  tev = FindEvent(fd);
  if (tev == nullptr) {
    MS_LOG(ERROR) << "event lookup fail fd:" << fd << ",events:" << events_;
    return BUS_ERROR;
  }
  (void)memset_s(&ev, sizeof(ev), 0, sizeof(ev));

  ev.events = events;
  ev.data.ptr = tev;

  ret = epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev);
  if (ret != 0) {
    MS_LOG(ERROR) << "epoll modify fail fd:" << fd << ",events:" << events << ",errno:" << errno;
    return BUS_ERROR;
  }
  return BUS_OK;
}

void EventLoop::AddDeletedEvent(Event *event) {
  // caller need check eventData is not nullptr
  std::list<Event *> deleteEventList;

  // if fd not found, push eventData into deleted_events_[fd]
  std::map<int, std::list<Event *>>::iterator fdIter = deleted_events_.find(event->fd);
  if (fdIter == deleted_events_.end()) {
    deleted_events_[event->fd].push_back(event);
    return;
  }

  // if fd found, check if same eventData ptr exists
  deleteEventList = fdIter->second;
  std::list<Event *>::iterator eventIter = deleteEventList.begin();
  bool found = false;
  while (eventIter != deleteEventList.end()) {
    if (*eventIter == event) {
      MS_LOG(WARNING) << "fd has been deleted before fd:" << event->fd << ",epoll_fd_:" << epoll_fd_;
      found = true;
      break;
    }
    eventIter++;
  }

  // if found same eventptr, do nothing
  if (found) {
    return;
  }
  deleted_events_[event->fd].push_back(event);
  return;
}

void EventLoop::RemoveDeletedEvents() {
  std::map<int, std::list<Event *>>::iterator fdIter = deleted_events_.begin();

  while (fdIter != deleted_events_.end()) {
    std::list<Event *> deleteEventList = fdIter->second;
    std::list<Event *>::iterator eventIter = deleteEventList.begin();

    while (eventIter != deleteEventList.end()) {
      Event *deleteEv = *eventIter;
      delete deleteEv;
      deleteEv = nullptr;
      eventIter++;
    }
    deleted_events_.erase(fdIter++);
  }
  deleted_events_.clear();
}

int EventLoop::FindDeletedEvent(const Event *tev) {
  std::map<int, std::list<Event *>>::iterator fdIter = deleted_events_.find(tev->fd);
  if (fdIter == deleted_events_.end()) {
    return 0;
  }

  std::list<Event *> deleteEventList = fdIter->second;
  std::list<Event *>::iterator eventIter = deleteEventList.begin();

  while (eventIter != deleteEventList.end()) {
    if (*eventIter == tev) {
      return 1;
    }
    eventIter++;
  }
  return 0;
}

void EventLoop::HandleEvent(const struct epoll_event *events, int nevent) {
  int i;
  int found;
  Event *tev = nullptr;

  for (i = 0; i < nevent; i++) {
    tev = reinterpret_cast<Event *>(events[i].data.ptr);

    if (tev != nullptr) {
      found = FindDeletedEvent(tev);

      if (found) {
        MS_LOG(WARNING) << "fd has been deleted from epoll fd:" << tev->fd << ",epoll_fd_:" << epoll_fd_;
        continue;
      }
      tev->handler(tev->fd, events[i].events, tev->data);
    }
  }
}

void EventLoop::Stop() {
  if (is_stop_) {
    return;
  }

  is_stop_ = true;
  uint64_t one = 1;

  if (write(task_queue__event_fd_, &one, sizeof(one)) != sizeof(one)) {
    MS_LOG(WARNING) << "fail to write task_queue__event_fd_ fd:" << task_queue__event_fd_ << ",errno:" << errno;
  }
  return;
}

}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore
