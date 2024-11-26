/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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
#include <algorithm>
#include <utility>
#include <signal.h>
#include <sys/prctl.h>
#include <pthread.h>
#include "common/debug/profiler/profiling_data_dumper.h"
#include "kernel/kernel.h"
#include "include/backend/debug/profiler/profiling.h"

namespace mindspore {
namespace profiler {
namespace ascend {

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__ANDROID__) && !defined(ANDROID) && !defined(__APPLE__)
bool Utils::IsFileExist(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return false;
  }
  return (access(path.c_str(), F_OK) == 0) ? true : false;
}

bool Utils::IsFileWritable(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return false;
  }
  return (access(path.c_str(), W_OK) == 0) ? true : false;
}

bool Utils::IsDir(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return false;
  }
  struct stat st = {0};
  int ret = lstat(path.c_str(), &st);
  if (ret != 0) {
    return false;
  }
  return S_ISDIR(st.st_mode) ? true : false;
}

bool Utils::CreateDir(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return false;
  }
  if (IsFileExist(path)) {
    return IsDir(path) ? true : false;
  }
  size_t pos = 0;
  static const int DEFAULT_MKDIR_MODE = S_IRUSR | S_IWUSR;
  while ((pos = path.find_first_of('/', pos)) != std::string::npos) {
    std::string base_dir = path.substr(0, ++pos);
    if (IsFileExist(base_dir)) {
      if (IsDir(base_dir)) {
        continue;
      } else {
        return false;
      }
    }
    if (mkdir(base_dir.c_str(), DEFAULT_MKDIR_MODE) != 0) {
      return false;
    }
  }
  return (mkdir(path.c_str(), DEFAULT_MKDIR_MODE) == 0) ? true : false;
}

std::string Utils::RealPath(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return "";
  }
  char realPath[PATH_MAX] = {0};
  if (realpath(path.c_str(), realPath) == nullptr) {
    return "";
  }
  return std::string(realPath);
}

std::string Utils::RelativeToAbsPath(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX) {
    return "";
  }
  if (path[0] != '/') {
    char pwd_path[PATH_MAX] = {0};
    if (getcwd(pwd_path, PATH_MAX) != nullptr) {
      return std::string(pwd_path) + "/" + path;
    }
    return "";
  }
  return std::string(path);
}

std::string Utils::DirName(const std::string &path) {
  if (path.empty()) {
    return "";
  }
  std::string temp_path = std::string(path.begin(), path.end());
  char *path_c = dirname(const_cast<char *>(temp_path.data()));
  return path_c ? std::string(path_c) : "";
}

uint64_t Utils::GetClockMonotonicRawNs() {
  struct timespec ts = {0};
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000 +
         static_cast<uint64_t>(ts.tv_nsec);  // To convert to nanoseconds, it needs to be 1000000000.
}

bool Utils::CreateDumpFile(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX || !CreateDir(DirName(path))) {
    return false;
  }
  int fd = creat(path.c_str(), S_IRUSR | S_IWUSR | S_IRGRP);
  return (fd < 0 || close(fd) != 0) ? false : true;
}

bool Utils::IsSoftLink(const std::string &path) {
  if (path.empty() || path.size() > PATH_MAX || !IsFileExist(path)) {
    return false;
  }
  struct stat st {};
  if (lstat(path.c_str(), &st) != 0) {
    return false;
  }
  return S_ISLNK(st.st_mode);
}

uint64_t Utils::GetTid() {
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__ANDROID__) && !defined(ANDROID) && !defined(__APPLE__)
  static thread_local uint64_t tid = static_cast<uint64_t>(syscall(SYS_gettid));
#else
  static thread_local uint64_t tid = 0;
#endif
  return tid;
}

uint64_t Utils::GetPid() {
  static thread_local uint64_t pid = static_cast<uint64_t>(getpid());
  return pid;
}

template <typename T>
void RingBuffer<T>::Init(size_t capacity) {
  capacity_ = capacity;
  mask_ = capacity_ - 1;
  data_queue_.resize(capacity);
  is_inited_ = true;
  is_quit_ = false;
}

template <typename T>
void RingBuffer<T>::UnInit() {
  if (is_inited_) {
    data_queue_.clear();
    read_index_ = 0;
    write_index_ = 0;
    idle_write_index_ = 0;
    capacity_ = 0;
    mask_ = 0;
    is_quit_ = true;
    is_inited_ = false;
    auto final_cycles_exceed_cnt = cycles_exceed_cnt_.load(std::memory_order_relaxed);
    if (final_cycles_exceed_cnt > 0) {
      MS_LOG(INFO) << "RingBuffer cycles exceed times: " << final_cycles_exceed_cnt;
      cycles_exceed_cnt_ = 0;
    }
    auto final_full_cnt = full_cnt_.load(std::memory_order_relaxed);
    if (final_full_cnt > 0) {
      MS_LOG(INFO) << "RingBuffer full times: " << final_full_cnt;
      full_cnt_ = 0;
    }
  }
}

template <typename T>
size_t RingBuffer<T>::Size() {
  size_t curr_read_index = read_index_.load(std::memory_order_relaxed);
  size_t curr_write_index = write_index_.load(std::memory_order_relaxed);
  if (curr_read_index > curr_write_index) {
    return capacity_ - (curr_read_index & mask_) + (curr_write_index & mask_);
  }
  return curr_write_index - curr_read_index;
}

template <typename T>
bool RingBuffer<T>::Push(T data) {
  size_t curr_read_index = 0;
  size_t curr_write_index = 0;
  size_t next_write_index = 0;
  size_t cycles = 0;
  static const size_t cycle_limit = 1024;
  do {
    if (!is_inited_ || is_quit_) {
      return false;
    }
    ++cycles;
    if (cycles >= cycle_limit) {
      cycles_exceed_cnt_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    curr_read_index = read_index_.load(std::memory_order_relaxed);
    curr_write_index = idle_write_index_.load(std::memory_order_relaxed);
    next_write_index = curr_write_index + 1;
    if ((next_write_index & mask_) == (curr_read_index & mask_)) {
      full_cnt_.fetch_add(1, std::memory_order_relaxed);
      MS_LOG(INFO) << "Buffer is full, push failed";
      return false;
    }
  } while (!idle_write_index_.compare_exchange_weak(curr_write_index, next_write_index));
  size_t index = curr_write_index & mask_;
  data_queue_[index] = std::move(data);
  ++write_index_;
  return true;
}

template <typename T>
bool RingBuffer<T>::Pop(T &data) {
  if (!is_inited_) {
    return false;
  }
  size_t curr_read_index = read_index_.load(std::memory_order_relaxed);
  size_t curr_write_index = write_index_.load(std::memory_order_relaxed);
  if ((curr_read_index & mask_) == (curr_write_index & mask_) && !is_quit_) {
    return false;
  }
  size_t index = curr_read_index & mask_;
  data = std::move(data_queue_[index]);
  read_index_++;
  return true;
}

Thread::Thread() : is_alive_(false), pid_(0), thread_name_("NPUProfiler") {}

Thread::~Thread() {
  if (is_alive_) {
    (void)pthread_cancel(pid_);
    (void)pthread_join(pid_, nullptr);
  }
}

void Thread::SetThreadName(const std::string &name) {
  if (!name.empty()) {
    thread_name_ = name;
  }
}

std::string Thread::GetThreadName() {
  return thread_name_;
}

int Thread::Start() {
  int ret = pthread_create(&pid_, nullptr, Execute, (void*)this);
  is_alive_ = (ret == 0) ? true : false;
  return ret;
}

int Thread::Stop() {
  return Join();
}

int Thread::Join() {
  int ret = pthread_join(pid_, nullptr);
  is_alive_ = (ret == 0) ? false : true;
  return ret;
}

void* Thread::Execute(void *args) {
  Thread *thr = (Thread *)args;
  prctl(PR_SET_NAME, (unsigned long)thr->GetThreadName().data());
  thr->Run();
  return nullptr;
}

ProfilingDataDumper::ProfilingDataDumper() : path_(""), start_(false), init_(false) {}

ProfilingDataDumper::~ProfilingDataDumper() { UnInit(); }

ProfilingDataDumper &ProfilingDataDumper::GetInstance() {
  static ProfilingDataDumper instance;
  return instance;
}

void ProfilingDataDumper::Init(const std::string &path, size_t capacity) {
  MS_LOG(INFO) << "init profiling data dumper, capacity: " << capacity;
  path_ = path;
  data_chunk_buf_.Init(capacity);
  init_.store(true);
}

void ProfilingDataDumper::UnInit() {
  MS_LOG(INFO) << "uninit profiling data dumper.";
  if (init_.load()) {
    data_chunk_buf_.UnInit();
    init_.store(false);
    start_.store(false);
    for (auto &f : fd_map_) {
      if (f.second != nullptr) {
        fclose(f.second);
        f.second = nullptr;
      }
    }
    fd_map_.clear();
  }
}

void ProfilingDataDumper::Start() {
  MS_LOG(INFO) << "start profiling data dumper.";
  if (!init_.load() || !Utils::CreateDir(path_) || !Thread::Start()) {
    MS_LOG(ERROR) << "init_.load() " << !init_.load() << !Utils::CreateDir(path_);
    return;
  }
  start_.store(true);
}

void ProfilingDataDumper::Stop() {
  MS_LOG(INFO) << "stop profiling data dumper.";
  if (start_.load() == true) {
    start_.store(false);
    Thread::Stop();
  }
  Flush();
}

void ProfilingDataDumper::GatherAndDumpData() {
  std::unordered_map<std::string, std::vector<uint8_t>> dataMap;
  uint64_t batchSize = 0;
  while (batchSize < kBatchMaxLen) {
    std::unique_ptr<BaseReportData> data{nullptr};
    if (MS_UNLIKELY(!data_chunk_buf_.Pop(data) || data == nullptr)) {
      break;
    }
    std::vector<uint8_t> encodeData = data->encode();
    batchSize += encodeData.size();
    const std::string &key = data->tag;
    auto iter = dataMap.find(key);
    if (iter == dataMap.end()) {
      dataMap.insert({key, encodeData});
    } else {
      iter->second.insert(iter->second.end(), encodeData.cbegin(), encodeData.cend());
    }
  }
  if (dataMap.size() > 0) {
    Dump(dataMap);
  }
}

void ProfilingDataDumper::Run() {
  for (;;) {
    if (!start_.load()) {
      break;
    }
    if (data_chunk_buf_.Size() > kNotifyInterval) {
      GatherAndDumpData();
    } else {
      usleep(kMaxWaitTimeUs);
    }
  }
}

void ProfilingDataDumper::Flush() {

    while (data_chunk_buf_.Size() != 0) {
    GatherAndDumpData();
  }
}

void ProfilingDataDumper::Report(std::unique_ptr<BaseReportData> data) {
  if (MS_UNLIKELY(!start_.load() || data == nullptr)) {
    return;
  }
  data_chunk_buf_.Push(std::move(data));
}

void ProfilingDataDumper::Dump(const std::unordered_map<std::string, std::vector<uint8_t>> &dataMap) {
  for (auto &data : dataMap) {
    FILE *fd = nullptr;
    const std::string dump_file = path_ + "/" + data.first;

    auto iter = fd_map_.find(dump_file);
    if (iter == fd_map_.end()) {
      if (!Utils::IsFileExist(dump_file) && !Utils::CreateDumpFile(dump_file)) {
        MS_LOG(WARNING) << "create file failed, dump_file: " << dump_file;
        continue;
      }
      fd = fopen(dump_file.c_str(), "ab");
      if (fd == nullptr) {
        MS_LOG(WARNING) << "create file failed, dump_file: " << dump_file;
        continue;
      }
      fd_map_.insert({dump_file, fd});
    } else {
      fd = iter->second;
    }
    fwrite(reinterpret_cast<const char *>(data.second.data()), sizeof(char), data.second.size(), fd);
    fflush(fd);
  }
}
#else
bool Utils::IsFileExist(const std::string &path) { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

bool Utils::IsFileWritable(const std::string &path) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}
bool Utils::IsDir(const std::string &path) { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }
bool Utils::CreateDir(const std::string &path) { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

std::string Utils::RealPath(const std::string &path) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

std::string Utils::RelativeToAbsPath(const std::string &path) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

std::string Utils::DirName(const std::string &path) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

uint64_t Utils::GetClockMonotonicRawNs() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

bool Utils::CreateDumpFile(const std::string &path) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

bool Utils::IsSoftLink(const std::string &path) { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

uint64_t Utils::GetTid() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

uint64_t Utils::GetPid() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

uint64_t Utils::getClockSyscnt() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

template <typename T>
void RingBuffer<T>::Init(size_t capacity) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

template <typename T>
void RingBuffer<T>::UnInit() {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

template <typename T>
size_t RingBuffer<T>::Size() {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

template <typename T>
bool RingBuffer<T>::Full() {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

template <typename T>
bool RingBuffer<T>::Push(T data) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

template <typename T>
T RingBuffer<T>::Pop() {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

template <typename T>
void RingBuffer<T>::Reset() {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

ProfilingDataDumper::ProfilingDataDumper() : path_(""), start_(false), init_(false) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

ProfilingDataDumper::~ProfilingDataDumper() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

ProfilingDataDumper &ProfilingDataDumper::GetInstance() {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

void ProfilingDataDumper::Init(const std::string &path, int32_t rank_id, size_t capacity) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

void ProfilingDataDumper::UnInit() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

void ProfilingDataDumper::Start() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

void ProfilingDataDumper::Stop() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

void ProfilingDataDumper::GatherAndDumpData() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

void ProfilingDataDumper::Flush() { MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows."; }

void ProfilingDataDumper::Report(std::unique_ptr<BaseReportData> data) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}

void ProfilingDataDumper::Dump(const std::map<std::string, std::vector<uint8_t>> &dataMap) {
  MS_LOG(INTERNAL_EXCEPTION) << "profiler not support cpu windows.";
}
#endif
}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore
