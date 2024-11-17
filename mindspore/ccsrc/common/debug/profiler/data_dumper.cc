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
#include "utils/log_adapter.h"
#include "common/debug/profiler/utils.h"
#include "common/debug/profiler/data_dumper.h"

namespace mindspore {
namespace profiler {

DataDumper::DataDumper() : name_("DataDumper"), path_(""), start_(false), init_(false) {}

DataDumper &DataDumper::GetInstance() {
  static DataDumper instance;
  return instance;
}
DataDumper::~DataDumper() { UnInit(); }

void DataDumper::Init(const std::string &name, const std::string &path, size_t capacity) {
  name_ = name;
  path_ = path;
  data_chunk_buf_.Init(capacity);
  init_.store(true);
}

void DataDumper::UnInit() {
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

void DataDumper::Start() {
  if (!init_.load() || Thread::Start() != 0) {
    return;
  }
  start_.store(true);
}

void DataDumper::Stop() {
  if (start_.load() == true) {
    start_.store(false);
    Thread::Stop();
  }
  Flush();
  MS_LOG(INFO) << name_ << " Dump finished, total size: " << dump_count_ << " bytes";
}

void DataDumper::GatherAndDumpData() {
  std::unordered_map<std::string, std::vector<uint8_t>> dataMap;
  uint64_t batchSize = 0;
  while (batchSize < kBatchMaxLen) {
    std::unique_ptr<BaseReportData> data{nullptr};
    if (UNLIKELY(!data_chunk_buf_.Pop(data) || data == nullptr)) {
      break;
    }
    std::vector<uint8_t> encodeData = data->encode();
    ++batchSize;
    const std::string &key = kReportFileTypeMap.at(static_cast<ReportFileType>(data->tag));
    auto iter = dataMap.find(key);
    if (iter == dataMap.end()) {
      dataMap.insert({key, encodeData});
    } else {
      iter->second.insert(iter->second.end(), encodeData.cbegin(), encodeData.cend());
    }
  }
  if (dataMap.size() > 0) {
    static bool create_flag = true;
    if (create_flag) {
      create_flag = !Utils::CreateDir(this->path_);
    }
    Dump(dataMap);
  }
}

void DataDumper::Run() {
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

void DataDumper::Flush() {
  while (data_chunk_buf_.Size() != 0) {
    GatherAndDumpData();
  }
}

void DataDumper::Report(std::unique_ptr<BaseReportData> data) {
  if (UNLIKELY(!start_.load() || data == nullptr)) {
    return;
  }
  data_chunk_buf_.Push(std::move(data));
}

void DataDumper::Dump(const std::unordered_map<std::string, std::vector<uint8_t>> &dataMap) {
  for (auto &data : dataMap) {
    FILE *fd = nullptr;
    const std::string dump_file = path_ + "/" + data.first;
    auto iter = fd_map_.find(dump_file);
    if (iter == fd_map_.end()) {
      if (!Utils::IsFileExist(dump_file) && !Utils::CreateFile(dump_file)) {
        continue;
      }
      fd = fopen(dump_file.c_str(), "ab");
      if (fd == nullptr) {
        continue;
      }
      fd_map_.insert({dump_file, fd});
    } else {
      fd = iter->second;
    }
    MS_LOG(INFO) << name_ << " Dump file path: " << dump_file << ", size: " << data.second.size();
    fwrite(reinterpret_cast<const char *>(data.second.data()), sizeof(char), data.second.size(), fd);
    dump_count_ += data.second.size();
  }
}
}  // namespace profiler
}  // namespace mindspore
