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

#ifndef MINDSPORE_MINDSPORE_CCSRC_DEBUG_DATA_DUMP_CSV_WRITER_H_
#define MINDSPORE_MINDSPORE_CCSRC_DEBUG_DATA_DUMP_CSV_WRITER_H_

#include <memory>
#include <map>
#include <string>
#include <fstream>
#include <mutex>
#include "utils/ms_utils.h"

namespace mindspore {
class CsvWriter {
 public:
  static CsvWriter &GetInstance();

  CsvWriter() = default;
  ~CsvWriter();
  DISABLE_COPY_AND_ASSIGN(CsvWriter)
  bool OpenFile(const std::string &path, const std::string &header = "", bool trunc = false);
  void CloseFile(const std::string &file_path) noexcept;
  template <typename T>
  void WriteToCsv(const T &val, const std::string &file_path, bool end_line = false) {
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

 private:
  const std::string kSeparator = ",";
  const std::string kEndLine = "\n";
  static std::map<std::string, std::ofstream> file_path_handler_map_;
};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_DEBUG_DATA_DUMP_CSV_WRITER_H_
