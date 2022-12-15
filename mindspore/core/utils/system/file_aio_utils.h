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

#ifndef MINDSPORE_CORE_UTILS_SYSTEM_FILE_AIO_UTILS_H_
#define MINDSPORE_CORE_UTILS_SYSTEM_FILE_AIO_UTILS_H_

#include <libaio.h>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "utils/hash_map.h"
#include "utils/system/file_system.h"

namespace mindspore {
namespace system {
using IocbPtr = iocb *;

struct FileAIOConf {
  size_t block_size;
  size_t queue_depth;
};

struct FileAIOContext {
 public:
  FileAIOContext() = default;
  ~FileAIOContext() = default;
  bool Initialize(size_t queue_depth);
  bool Finalize();

  io_context_t io_context_{nullptr};
  std::vector<IocbPtr> iocbs_;
  std::vector<io_event> events_;
  size_t queue_depth_{0};
};

class IocbHelper {
 public:
  IocbHelper(bool read, int fd, void *buf_base, size_t block_size, size_t byte_num, void *data,
             const std::vector<IocbPtr> &iocbs);
  size_t PrepareNextBatch();

 private:
  bool read_;
  int fd_;
  uint8_t *cur_buf_;
  size_t block_size_;
  size_t total_size_;
  void *data_;
  const std::vector<IocbPtr> &iocbs_;
  size_t batch_size_;
  size_t cur_batch_{0};
  int64_t cur_offset_{0};
  size_t last_block_size_;
  size_t total_block_num_;
  size_t last_batch_size_;
  size_t total_batch_num_;
};

using FileAIOSyncKey = size_t;

class FileAIOUtils {
 public:
  explicit FileAIOUtils(const FileAIOConf &config);
  ~FileAIOUtils();
  bool Read(const std::string &file_name, void *data, size_t byte_num);
  bool Write(const std::string &file_name, void *data, size_t byte_num);
  FileAIOSyncKey GetNextSyncKey();
  bool ReadAsync(const std::string &file_name, void *data, size_t byte_num, FileAIOSyncKey sync_key);
  bool WriteAsync(const std::string &file_name, void *data, size_t byte_num, FileAIOSyncKey sync_key);
  bool Wait(FileAIOSyncKey sync_key);

 private:
  bool FileAIOSync(bool read, const std::string &file_name, void *buf_base, size_t byte_num);
  bool FileAIOAsync(bool read, const std::string &file_name, void *buf_base, size_t byte_num, FileAIOSyncKey sync_key);
  int OpenFileForIO(const std::string &file_name);
  bool CheckAIOContextValid();
  bool SubmitIocb(size_t num);
  int GetEvents(size_t min, size_t max, std::vector<FileAIOSyncKey> *key);
  size_t UpdateAsyncEvents();

 private:
  FileAIOConf config_{};
  std::shared_ptr<FileSystem> file_system_;
  std::shared_ptr<FileAIOContext> aio_context_;
  std::vector<size_t> pending_events_;
  std::vector<FileAIOSyncKey> sync_keys_;
  std::mutex aio_mutex_;
};
}  // namespace system
}  // namespace mindspore
#endif  // MINDSPORE_CORE_UTILS_SYSTEM_FILE_AIO_UTILS_H_
