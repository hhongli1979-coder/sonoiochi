/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/engine/datasetops/source/agnews_op.h"

#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/engine/datasetops/source/csv_op.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sampler.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "minddata/dataset/engine/jagged_connector.h"

namespace mindspore {
namespace dataset {
AGNEWSOp::AGNEWSOp(
    int32_t num_workers, int64_t num_samples, int32_t worker_connector_size,
    int32_t op_connector_size, bool shuffle_files, int32_t num_devices,
    int32_t device_id, char field_delim,
    const std::vector<std::shared_ptr<BaseRecord>> &column_default,
    const std::vector<std::string> &column_name,
    std::vector<std::string> agnews_list)
    : CsvOp(agnews_list, field_delim_, column_default, column_name, num_workers,
            num_samples, worker_connector_size, op_connector_size,
            shuffle_files, num_devices, device_id),
      field_delim_(field_delim), column_default_list_(column_default),
      column_name_list_(column_name), agnews_files_list_(agnews_list) {}

Status AGNEWSOp::Init() {
  RETURN_IF_NOT_OK(filename_index_->insert(agnews_files_list_));

  int32_t safe_queue_size = static_cast<int32_t>(
      std::ceil(agnews_files_list_.size() / num_workers_) + 1);
  io_block_queues_.Init(num_workers_, safe_queue_size);

  RETURN_IF_NOT_OK(ParallelOp::CreateWorkerConnector(worker_connector_size_));
  jagged_rows_connector_ = std::make_unique<JaggedConnector>(
      num_workers_, 1, worker_connector_size_);

  return Status::OK();
}

Status AGNEWSOp::LoadFile(const std::string &file, int64_t start_offset,
                          int64_t end_offset, int32_t worker_id) {
  CsvParser csv_parser(worker_id, jagged_rows_connector_.get(), field_delim_,
                       column_default_list_, file);
  RETURN_IF_NOT_OK(csv_parser.InitCsvParser());
  csv_parser.SetStartOffset(start_offset);
  csv_parser.SetEndOffset(end_offset);
  std::ifstream ifs;
  ifs.open(file, std::ifstream::in);
  if (!ifs.is_open()) {
    RETURN_STATUS_UNEXPECTED("Error opening file: " + file);
  }

  csv_parser.Reset();
  try {
    while (ifs.good()) {
      // when ifstream reaches the end of file, the function get() return
      // std::char_traits<char>::eof() which is a 32-bit -1, it's not equal to
      // the 8-bit -1 on Euler OS. So instead of char, we use int to receive its
      // return value.
      int chr = ifs.get();
      int err = csv_parser.ProcessMessage(chr);
      if (err != 0) {
        if (err == -2)
          return Status(kMDInterrupted);
        RETURN_STATUS_UNEXPECTED(
            "Invalid file, failed to parse file: " + file + ":" +
            std::to_string(csv_parser.GetTotalRows() + 1) +
            ". Error message: " + csv_parser.GetErrorMessage());
      }
    }
  } catch (std::invalid_argument &ia) {
    std::string err_row = std::to_string(csv_parser.GetTotalRows() + 1);
    RETURN_STATUS_UNEXPECTED("Invalid data, " + file + ":" + err_row +
                             ", type does not match.");
  } catch (std::out_of_range &oor) {
    std::string err_row = std::to_string(csv_parser.GetTotalRows() + 1);
    RETURN_STATUS_UNEXPECTED("Invalid data, " + file + ":" + err_row +
                             ", out of range.");
  }
  return Status::OK();
}
Status AGNEWSOp::FillIOBlockQueue(const std::vector<int64_t> &i_keys) {
  int32_t queue_index = 0;
  int64_t pre_count = 0;
  int64_t start_offset = 0;
  int64_t end_offset = 0;
  bool finish = false;
  while (!finish) {
    std::vector<std::pair<std::string, int64_t>> file_index;
    if (!i_keys.empty()) {
      for (auto it = i_keys.begin(); it != i_keys.end(); ++it) {
        {
          if (!load_io_block_queue_) {
            break;
          }
        }
        file_index.emplace_back(
            std::pair<std::string, int64_t>((*filename_index_)[*it], *it));
      }
    } else {
      for (auto it = filename_index_->begin(); it != filename_index_->end();
           ++it) {
        {
          if (!load_io_block_queue_) {
            break;
          }
        }
        file_index.emplace_back(
            std::pair<std::string, int64_t>(it.value(), it.key()));
      }
    }
    for (auto file_info : file_index) {
      if (NeedPushFileToBlockQueue(file_info.first, &start_offset, &end_offset,
                                   pre_count)) {
        auto ioBlock = std::make_unique<FilenameBlock>(file_info.second,
                                                       start_offset, end_offset,
                                                       IOBlock::kDeIoBlockNone);
        RETURN_IF_NOT_OK(PushIoBlockQueue(queue_index, std::move(ioBlock)));
        queue_index = (queue_index + 1) % num_workers_;
      }

      pre_count += filename_numrows_[file_info.first];
    }

    if (pre_count <
        (static_cast<int64_t>(device_id_) + 1) * num_rows_per_shard_) {
      finish = false;
    } else {
      finish = true;
    }
  }

  RETURN_IF_NOT_OK(PostEndOfEpoch(queue_index));
  return Status::OK();
}
// A print method typically used for debugging
void AGNEWSOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nSample count: " << total_rows_ << "\nDevice id: " << device_id_
        << "\nNumber of devices: " << num_devices_
        << "\nShuffle files: " << ((shuffle_files_) ? "yes" : "no")
        << "\nAGNEWS files list:\n";
    for (int i = 0; i < agnews_files_list_.size(); ++i) {
      out << " " << agnews_files_list_[i];
    }
    out << "\n\n";
  }
}
Status AGNEWSOp::CalculateNumRowsPerShard() {
  for (auto it = filename_index_->begin(); it != filename_index_->end(); ++it) {
    int64_t count = CountTotalRows(it.value());
    filename_numrows_[it.value()] = count;
    num_rows_ += count;
  }
  if (num_rows_ == 0) {
    std::stringstream ss;
    for (int i = 0; i < agnews_files_list_.size(); ++i) {
      ss << " " << agnews_files_list_[i];
    }
    std::string file_list = ss.str();
    RETURN_STATUS_UNEXPECTED("Invalid data, data file may not suitable to read "
                             "with CSVDataset API. Check file path: " +
                             file_list + ".");
  }

  num_rows_per_shard_ =
      static_cast<int64_t>(std::ceil(num_rows_ * 1.0 / num_devices_));
  MS_LOG(DEBUG) << "Number rows per shard is " << num_rows_per_shard_;
  return Status::OK();
}

Status AGNEWSOp::ComputeColMap() {
  // Set the column name mapping (base class field)
  if (column_name_id_map_.empty()) {
    int count = 0;
    for (auto &p : column_name_list_) {
      column_name_id_map_[p] = count;
      count++;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}
int64_t AGNEWSOp::CountTotalRows(const std::string &file) {
  CsvParser csv_parser(0, jagged_rows_connector_.get(), field_delim_,
                       column_default_list_, file);
  Status rc = csv_parser.InitCsvParser();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to initialize CSV Parser. Error:" << rc;
    return 0;
  }
  std::ifstream ifs;
  ifs.open(file, std::ifstream::in);
  if (!ifs.is_open()) {
    return 0;
  }
  if (column_name_list_.empty()) {
    std::string tmp;
    getline(ifs, tmp);
  }
  csv_parser.Reset();
  while (ifs.good()) {
    int chr = ifs.get();
    if (csv_parser.CountRows(chr) != 0) {
      break;
    }
  }

  return csv_parser.GetTotalRows();
}
Status AGNEWSOp::CountAllFileRows(const std::vector<std::string> &files,
                                  int64_t *count) {
  *count = 0;
  for (auto file : files) {
    *count += CountTotalRows(file);
  }
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
