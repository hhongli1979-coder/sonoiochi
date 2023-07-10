/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "include/backend/debug/common/csv_writer.h"

#include <memory>
#include <map>
#include <utility>
#include "utils/system/env.h"
#include "utils/system/file_system.h"
#include "utils/file_utils.h"
#include "include/common/debug/common.h"

namespace mindspore {
CsvWriter &CsvWriter::GetInstance() {
  static CsvWriter instance = CsvWriter();
  return instance;
}

bool CsvWriter::OpenFile(const std::string &path, const std::string &header, bool trunc) {
  if (auto iter = file_path_handler_map_.find(path); iter != file_path_handler_map_.end()) {
    return true;
  }
  auto file_path = Common::CreatePrefixPath(path);
  if (!file_path.has_value()) {
    MS_LOG(WARNING) << "CreatePrefixPath failed, skipping current statistics";
    return false;
  }
  std::ofstream file_hander;
  // try to open file
  std::string file_path_value = file_path.value();
  std::shared_ptr<system::FileSystem> fs = system::Env::GetFileSystem();
  MS_EXCEPTION_IF_NULL(fs);
  bool first_time_opening = !fs->FileExist(file_path_value);
  ChangeFileMode(file_path_value, S_IWUSR);
  if (first_time_opening || trunc) {
    // remove any possible output from previous runs
    file_hander.open(file_path_value, std::ios::out | std::ios::trunc | std::ios::binary);
  } else {
    file_hander.open(file_path_value, std::ios::out | std::ios::app | std::ios::binary);
  }
  if (!file_hander.is_open()) {
    MS_LOG(WARNING) << "Open file " << file_path_value << " failed." << ErrnoToString(errno);
    return false;
  }
  if (first_time_opening || trunc) {
    file_hander << header;
    (void)file_hander.flush();
  }
  file_path_handler_map_.insert(std::pair<std::string, std::ofstream>(path, file_hander));
  MS_LOG(INFO) << "Opened file: " << file_path_value;
  return true;
}

template <typename T>
void CsvWriter::WriteToCsv(const T &val, const std::string &file_path, bool end_line) {
  if (auto iter = file_path_handler_map_.find(file_path); iter != file_path_handler_map_.end()) {
    auto file_handler = iter->second;
    file_handler << val;
    if (end_line) {
      file_handler << kEndLine;
      (void)file_handler.flush();
    } else {
      file_handler << kSeparator;
    }
  } else {
    MS_LOG(ERROR) << "File is not open for path: " << file_path;
  }
}

void CsvWriter::CloseFile(const std::string &file_path) noexcept {
  if (auto iter = file_path_handler_map_.find(file_path); iter != file_path_handler_map_.end()) {
    auto &file_handler = iter->second;
    if (file_handler.is_open()) {
      file_handler.close();
      ChangeFileMode(file_path, S_IRUSR);
      MS_LOG(INFO) << "Closed statistics dump file: " << file_path;
      return;
    }
  }
  MS_LOG(INFO) << "File: " << file_path << " is not open, no need to close.";
}

CsvWriter::~CsvWriter() {
  for (auto iter = file_path_handler_map_.cbegin(); iter != file_path_handler_map_.cend(); ++iter) {
    auto &file_name = iter->first;
    CloseFile(file_name);
  }
}
}  // namespace mindspore
