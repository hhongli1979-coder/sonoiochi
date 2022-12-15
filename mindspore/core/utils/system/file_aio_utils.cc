/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "utils/system/file_aio_utils.h"

#include <fcntl.h>
#include <libaio.h>
#include <memory>

#include "utils/log_adapter.h"
#include "utils/system/file_system.h"
#include "utils/system/env.h"
#include "utils/trace_base.h"

namespace mindspore {
namespace system {
constexpr int IoOk = 0;
bool FileAIOContext::Initialize(size_t queue_depth) {
  queue_depth_ = queue_depth;
  if (io_setup(SizeToInt(queue_depth), &io_context_) != IoOk) {
    MS_LOG(ERROR) << "Initialize file async io failed, io_setup error: " << errno;
    return false;
  }
  for (size_t i = 0; i < queue_depth_; ++i) {
    auto cb = new iocb;
    iocbs_.emplace_back(cb);
  }
  events_.resize(queue_depth_);
  return true;
}

bool FileAIOContext::Finalize() {
  for (auto cb : iocbs_) {
    delete cb;
  }
  iocbs_.clear();
  if (io_context_ != nullptr && io_destroy(io_context_) != IoOk) {
    MS_LOG(ERROR) << "Finalize file async io failed, io_destroy error: " << errno;
    return false;
  }
  return true;
}

IocbHelper::IocbHelper(bool read, int fd, void *buf_base, size_t block_size, size_t byte_num, void *data,
                       const std::vector<IocbPtr> &iocbs)
    : read_(read),
      fd_(fd),
      cur_buf_(reinterpret_cast<uint8_t *>(buf_base)),
      block_size_(block_size),
      total_size_(byte_num),
      data_(data),
      iocbs_(iocbs) {
  batch_size_ = iocbs_.size();
  last_block_size_ = total_size_ % block_size_;
  total_block_num_ = last_block_size_ == 0 ? total_size_ / block_size_ : total_size_ / block_size_ + 1;
  last_block_size_ = last_block_size_ == 0 ? block_size_ : last_block_size_;
  last_batch_size_ = total_block_num_ % batch_size_;
  total_batch_num_ = last_batch_size_ == 0 ? total_block_num_ / batch_size_ : total_block_num_ / batch_size_ + 1;
  last_batch_size_ = last_batch_size_ == 0 ? batch_size_ : last_batch_size_;
}

size_t IocbHelper::PrepareNextBatch() {
  if (cur_batch_ == total_batch_num_) {
    return 0;
  }
  const bool last_batch = cur_batch_ == total_batch_num_ - 1;
  size_t cur_batch_size = last_batch ? last_batch_size_ : batch_size_;
  for (size_t i = 0; i < cur_batch_size; ++i) {
    const bool last_block = (last_batch && i == cur_batch_size - 1);
    size_t cur_block_size = last_block ? last_block_size_ : block_size_;
    const auto &iocb = iocbs_[i];
    if (read_) {
      io_prep_pread(iocb, fd_, cur_buf_, cur_block_size, cur_offset_);
    } else {
      io_prep_pwrite(iocb, fd_, cur_buf_, cur_block_size, cur_offset_);
    }
    iocb->data = data_;
    MS_LOG(DEBUG) << "Prepare iocb for " << (read_ ? "reading" : "writing")
                  << ", buffer ptr: " << static_cast<void *>(cur_buf_) << ", byte size: " << cur_block_size
                  << ", offset: " << cur_offset_;
    cur_offset_ += SizeToLong(block_size_);
    cur_buf_ += block_size_;
  }
  cur_batch_ += 1;
  return cur_batch_size;
}

FileAIOUtils::FileAIOUtils(const FileAIOConf &config) {
  config_ = config;
  file_system_ = Env::GetFileSystem();
  aio_context_ = std::make_shared<FileAIOContext>();
  if (!aio_context_->Initialize(SizeToInt(config_.queue_depth))) {
    aio_context_->Finalize();
    aio_context_ = nullptr;
  }
}

FileAIOUtils::~FileAIOUtils() {
  if (aio_context_ != nullptr) {
    aio_context_->Finalize();
  }
}

int FileAIOUtils::OpenFileForIO(const std::string &file_name) {
  if (!file_system_->FileExist(file_name)) {
    MS_LOG(ERROR) << "File " << file_name << " does not exist.";
    return -1;
  }
  const auto ret = open(file_name.c_str(), O_CREAT | O_RDWR | O_DIRECT, 0644);
  if (ret < 0) {
    MS_LOG(ERROR) << "Open file " << file_name << " failed, errno: " << errno;
  }
  return ret;
}

bool FileAIOUtils::CheckAIOContextValid() {
  if (aio_context_ == nullptr || aio_context_->io_context_ == nullptr) {
    MS_LOG(ERROR) << "Invalid AIO context.";
    return false;
  }
  return true;
}

bool FileAIOUtils::SubmitIocb(size_t num) {
  const auto submit_ret = io_submit(aio_context_->io_context_, SizeToLong(num), aio_context_->iocbs_.data());
  MS_LOG(DEBUG) << "Submit iocb, num: " << num;
  if (submit_ret < 0 || IntToSize(submit_ret) != num) {
    MS_LOG(ERROR) << "io_sumbit failed, number of iocb submitted: " << num << ", return code: " << submit_ret;
    return false;
  }
  return true;
}

int FileAIOUtils::GetEvents(size_t min, size_t max, std::vector<FileAIOSyncKey> *key) {
  if (max > aio_context_->events_.size()) {
    aio_context_->events_.resize(max);
  }
  const auto get_events_ret =
    io_getevents(aio_context_->io_context_, SizeToLong(min), SizeToLong(max), aio_context_->events_.data(), nullptr);
  MS_LOG(DEBUG) << "Get io event, num: " << get_events_ret;
  if (get_events_ret < 0) {
    MS_LOG(ERROR) << "get_io_event failed, return code: " << get_events_ret;
    return get_events_ret;
  }
  const size_t events_num = IntToSize(get_events_ret);
  if (events_num < min) {
    MS_LOG(ERROR) << "get_io_event failed, number of events got: " << get_events_ret << ", it is expected between "
                  << min << " and " << max << ".";
    return get_events_ret;
  }
  for (size_t i = 0; i < events_num; ++i) {
    if (aio_context_->events_[i].data != nullptr) {
      key->emplace_back(*reinterpret_cast<FileAIOSyncKey *>(aio_context_->events_[i].data));
    }
  }
  return get_events_ret;
}

bool FileAIOUtils::FileAIOSync(bool read, const std::string &file_name, void *buf_base, size_t byte_num) {
  if (!CheckAIOContextValid()) {
    return false;
  }
  const auto fd = OpenFileForIO(file_name);
  if (fd < 0) {
    return false;
  }
  std::unique_lock<std::mutex> lock(aio_mutex_);
  IocbHelper iocb_helper(read, fd, buf_base, config_.block_size, byte_num, nullptr, aio_context_->iocbs_);
  auto batch_size = iocb_helper.PrepareNextBatch();
  while (batch_size != 0) {
    if (!SubmitIocb(batch_size)) {
      return false;
    }
    std::vector<FileAIOSyncKey> keys;
    const auto get_events_ret = GetEvents(batch_size, batch_size, &keys);
    if (get_events_ret < 0 || IntToSize(get_events_ret) < batch_size) {
      return false;
    }
    batch_size = iocb_helper.PrepareNextBatch();
  }
  return true;
}

FileAIOSyncKey FileAIOUtils::GetNextSyncKey() {
  const FileAIOSyncKey next_key = sync_keys_.size();
  sync_keys_.emplace_back(next_key);
  pending_events_.emplace_back(0);
  return next_key;
}

size_t FileAIOUtils::UpdateAsyncEvents() {
  size_t update_num;
  size_t total_update_num = 0;
  do {
    std::vector<FileAIOSyncKey> keys;
    update_num = GetEvents(0, SizeToLong(config_.queue_depth), &keys);
    total_update_num += update_num;
    for (const auto key : keys) {
      pending_events_[key] -= 1;
    }
  } while (update_num == config_.queue_depth);
  MS_LOG(DEBUG) << "Update " << total_update_num << " async io events";
  return total_update_num;
}

bool FileAIOUtils::FileAIOAsync(bool read, const std::string &file_name, void *buf_base, size_t byte_num,
                                FileAIOSyncKey sync_key) {
  if (!CheckAIOContextValid()) {
    return false;
  }
  const auto fd = OpenFileForIO(file_name);
  if (fd < 0) {
    return false;
  }
  std::unique_lock<std::mutex> lock(aio_mutex_);
  (void)UpdateAsyncEvents();
  auto key_ptr = sync_keys_.data() + sync_key;
  IocbHelper iocb_helper(read, fd, buf_base, config_.block_size, byte_num, key_ptr, aio_context_->iocbs_);
  auto batch_size = iocb_helper.PrepareNextBatch();
  while (batch_size != 0) {
    if (!SubmitIocb(batch_size)) {
      return false;
    }
    pending_events_[sync_key] += batch_size;
    (void)UpdateAsyncEvents();
    batch_size = iocb_helper.PrepareNextBatch();
  }
  return true;
}

bool FileAIOUtils::Wait(FileAIOSyncKey sync_key) {
  while (pending_events_[sync_key] != 0) {
    std::vector<FileAIOSyncKey> keys;
    const auto ret = GetEvents(0, SizeToLong(config_.queue_depth), &keys);
    if (ret < 0) {
      MS_LOG(ERROR) << "Get io events failed for waiting async io, sync key: " << sync_key;
    }
    for (const auto key : keys) {
      pending_events_[key] -= 1;
    }
  }
  return true;
}

bool FileAIOUtils::Read(const std::string &file_name, void *data, size_t byte_num) {
  MS_LOG(DEBUG) << "Read " << byte_num << " bytes from " << file_name;
  return FileAIOSync(true, file_name, data, byte_num);
}

bool FileAIOUtils::Write(const std::string &file_name, void *data, size_t byte_num) {
  MS_LOG(DEBUG) << "Write " << byte_num << " bytes to " << file_name;
  return FileAIOSync(false, file_name, data, byte_num);
}

bool FileAIOUtils::ReadAsync(const std::string &file_name, void *data, size_t byte_num,
                             mindspore::system::FileAIOSyncKey sync_key) {
  MS_LOG(DEBUG) << "Read " << byte_num << " bytes from " << file_name;
  return FileAIOAsync(true, file_name, data, byte_num, sync_key);
}

bool FileAIOUtils::WriteAsync(const std::string &file_name, void *data, size_t byte_num,
                              mindspore::system::FileAIOSyncKey sync_key) {
  MS_LOG(DEBUG) << "Write " << byte_num << " bytes to " << file_name;
  return FileAIOAsync(false, file_name, data, byte_num, sync_key);
}

}  // namespace system
}  // namespace mindspore
