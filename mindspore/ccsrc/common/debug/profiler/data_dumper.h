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
#ifndef MINDSPORE_CCSRC_COMMON_DEBUG_PROFILER_DATA_DUMPER_H
#define MINDSPORE_CCSRC_COMMON_DEBUG_PROFILER_DATA_DUMPER_H

#include <atomic>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <unistd.h>
#include "include/common/visible.h"
#include "common/debug/profiler/thread.h"
#include "common/debug/profiler/report_data.h"
#include "common/debug/profiler/ring_buffer.h"


namespace mindspore {
namespace profiler {

constexpr size_t kBatchMaxLen = 1000;
constexpr size_t kNotifyInterval = 100;
constexpr size_t kMaxWaitTimeUs = 1000;

class COMMON_EXPORT DataDumper : public Thread {
 public:
  explicit DataDumper();
  virtual ~DataDumper();
  void Init(const std::string &name, const std::string &path, size_t capacity);
  void UnInit();
  void Report(std::unique_ptr<BaseReportData> data);
  void Start();
  void Stop();
  static DataDumper &GetInstance();

 private:
  void Flush();
  void Dump(const std::unordered_map<std::string, std::vector<uint8_t>> &dataMap);
  void Run();
  void GatherAndDumpData();

 private:
  std::string name_;
  std::string path_;
  std::atomic<bool> start_;
  std::atomic<bool> init_;
  RingBuffer<std::unique_ptr<BaseReportData>> data_chunk_buf_;
  std::unordered_map<std::string, FILE *> fd_map_;
  uint64_t dump_count_{0};
};
}  // namespace profiler
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_COMMON_DEBUG_PROFILER_DATA_DUMPER_H
