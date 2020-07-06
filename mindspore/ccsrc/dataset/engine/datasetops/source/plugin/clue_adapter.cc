/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "dataset/engine/datasetops/source/plugin/clue_adapter.h"
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include "common/utils.h"

namespace mindspore {
namespace dataset {

Status ClueAdapter::Open(const nlohmann::json &args, int32_t num_workers) {
  num_workers_ = num_workers;
  RETURN_IF_NOT_OK(ParseArgs(args));
  RETURN_IF_NOT_OK(InitFileStream());
  RETURN_IF_NOT_OK(InitSchema());
  RETURN_IF_NOT_OK(ScanFile(kCreateIndex));
  return Status::OK();
}

Status ClueAdapter::GetNextById(const int64_t &row_id, TensorRow *tensor_row, int32_t worker_id) {
  auto address = address_idx_[row_id];
  auto &io_seekg = file_streams_random_[worker_id][address[0]]->seekg(address[1], std::ios::beg);
  if (!io_seekg.good() || io_seekg.fail() || io_seekg.bad()) {
    RETURN_STATUS_UNEXPECTED("Failed to seek file address " + std::to_string(address[1]));
  }

  std::vector<char> line_vec(address[2]);
  auto &io_read = file_streams_random_[worker_id][address[0]]->read(reinterpret_cast<char *>(&line_vec[0]), address[2]);
  if (!io_read.good() || io_read.fail() || io_read.bad()) {
    RETURN_STATUS_UNEXPECTED("Failed to read file, by offset: " + std::to_string(address[2]));
  }

  std::string line(line_vec.begin(), line_vec.end());
  try {
    nlohmann::json js = nlohmann::json::parse(line);
    for (const auto &p : cols_to_keyword_) {
      std::shared_ptr<Tensor> tensor;
      RETURN_IF_NOT_OK(GetValue(js, p.second, &tensor));
      tensor_row->push_back(std::move(tensor));
    }
  } catch (const std::exception &err) {
    RETURN_STATUS_UNEXPECTED("Failed to load json file");
  }
  return Status::OK();
}

Status ClueAdapter::ParseArgs(const nlohmann::json &args) {
  try {
    for (const auto &f : args["files"]) {
      file_paths_.push_back(f);
    }
  } catch (const std::exception &err) {
    RETURN_STATUS_UNEXPECTED("Failed to get dataset files");
  }
  if (file_paths_.empty()) {
    RETURN_STATUS_UNEXPECTED("Dataset file list is empty");
  }

  try {
    for (const auto &el : args["columns"].items()) {
      cols_to_keyword_[el.key()] = split(el.value(), '/');
    }
  } catch (const std::exception &err) {
    RETURN_STATUS_UNEXPECTED("Failed to parse columns");
  }
  if (cols_to_keyword_.empty()) {
    RETURN_STATUS_UNEXPECTED("Column list is empty");
  }
  return Status::OK();
}

Status ClueAdapter::InitFileStream() {
  file_streams_random_ =
    std::vector<std::vector<std::shared_ptr<std::fstream>>>(num_workers_, std::vector<std::shared_ptr<std::fstream>>{});
  for (uint32_t i = 0; i < num_workers_; i++) {
    for (const auto &file : file_paths_) {
      std::shared_ptr<std::fstream> fs = std::make_shared<std::fstream>();
      fs->open(common::SafeCStr(file), std::ios::in | std::ios::binary);
      if (!fs->good()) {
        RETURN_STATUS_UNEXPECTED("Failed to open file: " + file);
      }
      file_streams_random_[i].push_back(fs);
    }
  }
  MS_LOG(DEBUG) << "Open files successfully.";
  return Status::OK();
}

Status ClueAdapter::InitSchema() {
  for (auto &p : cols_to_keyword_) {
    RETURN_IF_NOT_OK(
      data_schema_.AddColumn(ColDescriptor(p.first, DataType(DataType::DE_UINT8), TensorImpl::kFlexible, 1)));
  }
  return Status::OK();
}

Status ClueAdapter::Close() {
  for (const auto &vec_file : file_streams_random_) {
    for (const auto &file : vec_file) {
      file->close();
    }
  }
  return Status::OK();
}

std::vector<std::string> ClueAdapter::split(const std::string &s, char delimiter) {
  std::vector<std::string> res;
  std::stringstream ss(s);
  std::string item;

  while (getline(ss, item, delimiter)) {
    res.push_back(item);
  }
  return res;
}

Status ClueAdapter::GetValue(const nlohmann::json &js, std::vector<std::string> key_chain, std::shared_ptr<Tensor> *t) {
  nlohmann::json cursor = js;
  for (const auto &key : key_chain) {
    if (cursor.find(key) != cursor.end()) {
      cursor = cursor[key];
    } else {
      RETURN_STATUS_UNEXPECTED("Failed to find key: " + key);
    }
  }
  std::string final_str = key_chain.back();
  switch (cursor.type()) {
    case nlohmann::detail::value_t::string:
      RETURN_IF_NOT_OK(Tensor::CreateTensor(t, {cursor.get<std::string>()}, TensorShape::CreateScalar()));
      break;

    case nlohmann::detail::value_t::number_integer:
      RETURN_IF_NOT_OK(
        Tensor::CreateTensor(t, TensorImpl::kFlexible, TensorShape::CreateScalar(), DataType(DataType::DE_INT32)));
      RETURN_IF_NOT_OK((*t)->SetItemAt<int32_t>({0}, cursor.get<int32_t>()));
      break;
    case nlohmann::detail::value_t::number_unsigned:
      RETURN_IF_NOT_OK(
        Tensor::CreateTensor(t, TensorImpl::kFlexible, TensorShape::CreateScalar(), DataType(DataType::DE_INT32)));
      RETURN_IF_NOT_OK((*t)->SetItemAt<int32_t>({0}, cursor.get<uint32_t>()));
      break;
    case nlohmann::detail::value_t::number_float:
      RETURN_IF_NOT_OK(
        Tensor::CreateTensor(t, TensorImpl::kFlexible, TensorShape::CreateScalar(), DataType(DataType::DE_FLOAT32)));
      RETURN_IF_NOT_OK((*t)->SetItemAt<int32_t>({0}, cursor.get<float>()));
      break;
    case nlohmann::detail::value_t::array:
      RETURN_IF_NOT_OK(Tensor::CreateTensor(t, {cursor.get<std::vector<std::string>>()}, TensorShape::CreateScalar()));
      break;
    default:
      break;
  }
  return Status::OK();
}

Status ClueAdapter::ScanFile(ScanFileOption scan_file_option) {
  uint64_t row_id = 0;
  uint64_t start_idx = 0;
  for (uint64_t i = 0; i < file_paths_.size(); i++) {
    std::ifstream handle(file_paths_[i]);
    if (!handle.is_open()) {
      RETURN_STATUS_UNEXPECTED("Failed to open file for indexes : " + file_paths_[i]);
    }

    std::string line;
    while (getline(handle, line)) {
      if (line.empty()) {
        start_idx++;
        continue;
      }
      if (scan_file_option == kSkipIndex) {
        row_id++;
        continue;
      }
      std::vector<uint64_t> row_offset = {i, start_idx, line.size()};
      address_idx_.push_back(std::move(row_offset));
      start_idx += line.size() + 1;
      row_id++;
    }
  }
  num_rows_ = row_id;
  return Status::OK();
}

Status ClueAdapter::CountRowsByClass(const nlohmann::json &dataset_args, std::vector<int64_t> *count_class_rows) {
  RETURN_IF_NOT_OK(ParseArgs(dataset_args));
  RETURN_IF_NOT_OK(InitFileStream());
  RETURN_IF_NOT_OK(ScanFile(kSkipIndex));
  count_class_rows->push_back(num_rows_);
  RETURN_IF_NOT_OK(Close());
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
