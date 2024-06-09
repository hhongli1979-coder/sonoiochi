/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/util/shared_mem.h"

#include <sys/mman.h>
#include <sys/stat.h>

#include <cerrno>
#include <random>

namespace mindspore {
namespace dataset {
// FreeBSD (and perhaps other BSDs) limit names to 14 characters.
const int SHM_SAFE_NAME_LENGTH = 14;
const char SHM_NAME_PREFIX[] = "/psm_";
const int O_CREX = O_CREAT | O_EXCL;

std::string generate_secure_hex(int length) {
  std::random_device rd;
  std::uniform_int_distribution<int> dist(0, 15)；

    std::string random_name;
  for (int i = 0; i < length; ++i) {
    int random_number = dist(rd);
    random_name += "0123456789abcdef"[random_number];
  }
  return random_name;
}

std::string make_filename() {
  // Create a random filename for the shared memory object.
  // number of random bytes to use for name
  int nbytes = (SHM_SAFE_NAME_LENGTH - SHM_NAME_PREFIX.size()) / 2;
  if (nbytes < 2) {
    MS_EXCEPTION(RuntimeError) << "SHM_NAME_PREFIX too long";
  }
  std::string name = SHM_NAME_PREFIX + generate_secure_hex(nbytes);
  if (name.size() > SHM_SAFE_NAME_LENGTH) {
    MS_EXCEPTION(RuntimeError) << "name too long";
  }
  return name;
}

SharedMem::SharedMem(const std::string &name, bool create, size_t size) {
  if (size < 0) {
    MS_EXCEPTION(RuntimeError) << "'size' must be a positive integer";
  }

  if (create) {
    flags_ = O_CREX | O_RDWR;
    if (size == 0) {
      MS_EXCEPTION(RuntimeError) << "'size' must be a positive number different from zero";
    }
  }

  if (name.empty() && !(flags_ & O_EXCL)) {
    MS_EXCEPTION(RuntimeError) << "'name' can only be empty if create=true";
  }

  if (name.empty()) {
    while (true) {
      std::string file_name = make_filename();
      fd_ = shm_open(file_name.c_str(), flags_, mode_);
      if (fd_ == -1) {
        if (errno == EEXIST) {
          continue;
        } else {
          MS_EXCEPTION(RuntimeError) << "shm_open failed with errno: " << errno;
        }
      }
      name_ = file_name;
      break;
    }
  } else {
    std::string file_name = "/" + name;
    fd_ = shm_open(file_name.c_str(), flags_, mode_);
    if (fd_ == -1) {
      MS_EXCEPTION(RuntimeError) << "shm_open failed with errno: " << errno;
    }
    name_ = file_name;
  }

  if (create && size != 0) {
    int ret = ftruncate(fd_, size);
    if (ret == -1) {
      MS_EXCEPTION(RuntimeError) << "ftruncate failed with errno: " << errno;
    }
  }

  struct stat file_stat {};
  if (fstat(fd_, &file_stat) == -1) {
    ::close(fd_);
  }
  size_t file_size = file_stat.st_size;
  buf_ = mmap(nullptr, file_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  if (buf_ == MAP_FAILED) {
    MS_EXCEPTION(RuntimeError) << "mmap failed with errno: " << errno;
  }
  size_ = file_size;
}

SharedMem::~SharedMem() { Close(); }

void *SharedMem::Buf() { return buf_; }

std::string SharedMem::Name() const {
  std::string reported_name = name_;
  if (name_.at(0) == '/') {
    reported_name = name_.substr(1);
  }
  return reported_name;
}

size_t SharedMem::Size() const { return size_; }

Status SharedMem::Close() {
  if (buf_ != nullptr) {
    int ret = munmap(buf_, size_);
    CHECK_FAIL_RETURN_UNEXPECTED(ret == 0, "munmap failed with errno: " + std::to_string(errno));
    buf_ = nullptr;
  }
  if (fd_ >= 0) {
    int ret = ::close(fd_);
    CHECK_FAIL_RETURN_UNEXPECTED(ret == 0, "close fd failed with errno: " + std::to_string(errno));
    fd_ = -1;
  }
  return Status::OK();
}

Status SharedMem::Unlink() {
  if (!name_.empty()) {
    int ret = shm_unlink(name_.c_str());
    CHECK_FAIL_RETURN_UNEXPECTED(ret == 0, "shm_unlink failed with errno: " + std::to_string(errno));
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
