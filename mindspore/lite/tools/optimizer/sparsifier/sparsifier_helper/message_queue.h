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

#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_MESSAGE_QUEUE_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_MESSAGE_QUEUE_H_
#include <pthread.h>
#include <queue>
namespace mindspore {
namespace opt {
template<typename T>
class MessageQueue {
 public:
  explicit MessageQueue() {
    pthread_rwlock_init(&rwlock_, NULL);
  };
  ~MessageQueue() {
    pthread_rwlock_destroy(&rwlock_);
  }
  bool empty() {
    bool ret = false;
    int lock_ret = 0;
    lock_ret = pthread_rwlock_rdlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    ret = queue_.empty();
    lock_ret = pthread_rwlock_unlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    if (lock_ret != 0) {
      MS_LOG(ERROR) << "empty() is not thread safe, result is untrustable.";
    }
    return ret;
  }
  const T &front() {
    int lock_ret = 0;
    lock_ret = pthread_rwlock_rdlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    T &ret = queue_.front();
    lock_ret = pthread_rwlock_unlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    if (lock_ret != 0) {
      MS_LOG(ERROR) << "empty() is not thread safe, result is untrustable.";
    }
    return ret;
  }
  void pop() {
    int lock_ret = 0;
    lock_ret = pthread_rwlock_wrlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    queue_.pop();
    lock_ret = pthread_rwlock_unlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    if (lock_ret != 0) {
      MS_LOG(ERROR) << "empty() is not thread safe, result is untrustable.";
    }
  }
  void push(const T &val) {
    int lock_ret = 0;
    lock_ret = pthread_rwlock_wrlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    queue_.push(val);
    lock_ret = pthread_rwlock_unlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    if (lock_ret != 0) {
      MS_LOG(ERROR) << "empty() is not thread safe, result is untrustable.";
    }
  }
  size_t size() {
    size_t ret;
    int lock_ret = 0;
    lock_ret = pthread_rwlock_rdlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    ret = queue_.size();
    lock_ret = pthread_rwlock_unlock(&rwlock_);
    MS_ASSERT(lock_ret == 0);
    if (lock_ret != 0) {
      MS_LOG(ERROR) << "empty() is not thread safe, result is untrustable.";
    }
    return ret;
  }
 private:
  pthread_rwlock_t rwlock_;
  std::queue<T> queue_;
};
}  // namespace opt
}  // namespace mindspore

#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_MESSAGE_QUEUE_H_
