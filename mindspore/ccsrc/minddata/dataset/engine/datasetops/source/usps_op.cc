/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/engine/datasetops/source/usps_op.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <set>
#include <utility>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/db_connector.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace dataset {

constexpr int64_t kUSPSTrainFileLength = 24913801;
constexpr int64_t kUSPSTestFileLength = 6850221;
constexpr int64_t kUSPSTrainNum = 7291;
constexpr int64_t kUSPSTestNum = 2007;
constexpr int64_t kUSPSImageHeight = 16;
constexpr int64_t kUSPSImageWidth = 16;
constexpr int64_t kUSPSImageChannel = 1;
constexpr int64_t kUSPSImageSize = kUSPSImageHeight * kUSPSImageWidth * kUSPSImageChannel;

USPSOp::Builder::Builder() : dir_(""), usage_(""), sampler_(nullptr), schema_(nullptr) {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  num_workers_ = cfg->num_parallel_workers();
  op_connector_size_ = cfg->op_connector_size();
}

Status USPSOp::Builder::SanityCheck() {
  const std::set<std::string> valid_usages = {"train", "test"};
  Path dir(dir_);
  std::string err_msg;
  err_msg += dir.IsDirectory() == false
             ? "Invalid parameter, USPS path is invalid or not set, path: " + dir_ + ".\n"
             : "";
  err_msg += valid_usages.find(usage_) == valid_usages.end()
             ? "Invalid parameter, usage must be 'train' or 'test', but got " + usage_ + ".\n"
             : "";
  err_msg += num_workers_ <= 0
             ? "Invalid parameter, num_parallel_workers must be greater than 0, but got " + std::to_string(num_workers_) + ".\n"
             : "";
  return err_msg.empty() ? Status::OK() : Status(StatusCode::kMDUnexpectedError, __LINE__, __FILE__, err_msg);
}

Status USPSOp::Builder::Build(std::shared_ptr<USPSOp> *ptr) {
  RETURN_IF_NOT_OK(SanityCheck());

  // set sampler_
  if (sampler_ == nullptr) {
    const int64_t num_samples = 0;
    const int64_t start_index = 0;
    sampler_ = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  }
  // set schema_
  schema_ = std::make_unique<DataSchema>();
  RETURN_IF_NOT_OK(
    schema_->AddColumn(
      ColDescriptor("image", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)
    )
  );
  TensorShape scalar = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(
    schema_->AddColumn(
      ColDescriptor("label", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar)
    )
  );
  // build op
  *ptr = std::make_shared<USPSOp>(dir_, usage_, std::move(schema_), std::move(sampler_),
                                  num_workers_, op_connector_size_);
  return Status::OK();
}



USPSOp::USPSOp(const std::string folder_path, const std::string &usage, std::unique_ptr<DataSchema> data_schema,
               std::shared_ptr<SamplerRT> sampler, int32_t num_workers, int32_t queue_size)
  : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
    usage_(usage),
    folder_path_(folder_path),
    data_schema_(std::move(data_schema)),
    use_train_(false),
    use_test_(false),
    train_path_(""),
    test_path_("") {
  io_block_queues_.Init(num_workers, queue_size);
}

void USPSOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows:" << num_rows_ << "\nUSPS Directory: " << folder_path_ << "\n\n";
  }
}

// Derived from RandomAccessOp
Status USPSOp::GetClassIds(std::map<int32_t, std::vector<int64_t>> *class2indices) const {
  if (class2indices == nullptr || !class2indices->empty()) {
    RETURN_STATUS_UNEXPECTED(
      "Map for storing class-indices pair is nullptr or has been set in other place,"
      "it must be empty before using GetClassIds.");
  }
  if (image_label_pairs_.empty()) {
    RETURN_STATUS_UNEXPECTED("No image found in dataset, please check if Op read images successfully or not.");
  }

  for (uint64_t i = 0; i < image_label_pairs_.size(); ++i) {
    uint32_t label = image_label_pairs_[i].second;
    (*class2indices)[label].push_back(i);
  }
  for (auto &pair : (*class2indices)) {
    pair.second.shrink_to_fit();
  }
  return Status::OK();
}

// Load 1 TensorRow (image,label) using 1 USPSImageLabelPair.
Status USPSOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  USPSImageLabelPair usps_image_label_pair = image_label_pairs_[row_id];
  std::shared_ptr<Tensor> image, label;
  // make a copy of cached tensor
  RETURN_IF_NOT_OK(Tensor::CreateFromTensor(usps_image_label_pair.first, &image));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(usps_image_label_pair.second, &label));
  (*trow) = TensorRow(row_id, {std::move(image), std::move(label)});
  if (usage_ == "train") {
    trow->setPath({train_path_.toString()});
  } else if (usage_ == "test") {
    trow->setPath({test_path_.toString()});
  }
  return Status::OK();
}

Status USPSOp::ComputeColMap() {
  // set the column name map (base class field)
  if (column_name_id_map_.empty()) {
    for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->column(i).name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status USPSOp::CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count) {
  // the logic of counting the number of samples
  std::shared_ptr<USPSOp> op;
  RETURN_IF_NOT_OK(Builder().SetDir(dir).SetUsage(usage).Build(&op));

  RETURN_IF_NOT_OK(op->GetFiles());

  *count = 0;
  RETURN_IF_NOT_OK(op->CountLines(count));

  return Status::OK();
}

Status USPSOp::GetFiles() {
  if (usage_ == "train") {
    use_train_ = true;
  } else if (usage_ == "test") {
    use_test_ = true;
  }
  // match usage == "" or "all"
//  else {
//
//    use_train_ = true;
//    use_test_ = true;
//  }

  const Path train_file_name("usps");
  const Path test_file_name("usps.t");
  Path root_dir(folder_path_);

  if (use_train_) {
    train_path_ = root_dir / train_file_name;
    CHECK_FAIL_RETURN_UNEXPECTED(
      train_path_.Exists() && !train_path_.IsDirectory(),
      "Invalid file, failed to find USPS train data file: " + train_path_.toString()
    );
    MS_LOG(INFO) << "USPS operator found train data file " << train_path_.toString() << ".";
  }

  if (use_test_) {
    test_path_ = root_dir / test_file_name;
    CHECK_FAIL_RETURN_UNEXPECTED(
      test_path_.Exists() && !test_path_.IsDirectory(),
      "Invalid file, failed to find USPS test data file: " + test_path_.toString()
    );
    MS_LOG(INFO) << "USPS operator found test data file " << test_path_.toString() << ".";
  }

  return Status::OK();
}

Status USPSOp::CountLines(int64_t *count) {
  if (use_train_) {
    CHECK_FAIL_RETURN_UNEXPECTED(
      train_path_.Exists() && !train_path_.IsDirectory(),
      "Invalid file, failed to find USPS train data file: " + train_path_.toString()
    );
    std::ifstream train_file_reader;
    train_file_reader.open(train_path_.toString(), std::ios::in);
    CHECK_FAIL_RETURN_UNEXPECTED(
      train_file_reader.is_open(),
      "Invalid file, failed to open USPS train data file: " + train_path_.toString()
    );
    RETURN_IF_NOT_OK(this->CheckAndCount(train_path_, train_file_reader, count, kUSPSTrainFileLength, kUSPSTrainNum));
    train_file_reader.close();
  }

  if (use_test_) {
    CHECK_FAIL_RETURN_UNEXPECTED(
      test_path_.Exists() && !test_path_.IsDirectory(),
      "Invalid file, failed to find USPS test data file: " + test_path_.toString()
    );
    std::ifstream test_file_reader;
    test_file_reader.open(test_path_.toString(), std::ios::in);
    CHECK_FAIL_RETURN_UNEXPECTED(
      test_file_reader.is_open(),
      "Invalid file, failed to open USPS test data file: " + test_path_.toString()
    );
    RETURN_IF_NOT_OK(this->CheckAndCount(test_path_, test_file_reader, count, kUSPSTestFileLength, kUSPSTestNum));
    test_file_reader.close();
  }

  return Status::OK();
}

Status USPSOp::CheckAndCount(const Path &file_path, std::ifstream &file_reader, int64_t *count,
                             const int64_t expected_file_len, const int64_t expected_line_num) {
  int64_t file_len = file_reader.seekg(0, std::ios::end).tellg();
  (void)file_reader.seekg(0, std::ios::beg);
  CHECK_FAIL_RETURN_UNEXPECTED(
    file_len == expected_file_len,
    "Invalid file, USPS data file is corrupted: " + file_path.toString()
  );

  std::string line;
  int64_t line_num = 0;
  while (std::getline(file_reader, line)) {
    if (!line.empty()) {
      line_num++;
    }
    // may check every line here
  }
  CHECK_FAIL_RETURN_UNEXPECTED(
    line_num == expected_line_num,
    "Invalid data, got truncated data len: " + std::to_string(line_num) +
    ", which is not equal to real data len: " + std::to_string(expected_line_num) +
    " for " + file_path.toString()
  );

  *count += line_num;
  return Status::OK();
}


Status USPSOp::LaunchThreadsAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Pipeline init failed, Execution tree not set.");
  }
  RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(
    tree_->LaunchWorkers(num_workers_, std::bind(&USPSOp::WorkerEntry, this, std::placeholders::_1), "", id())
  );
  TaskManager::FindMe()->Post();

  RETURN_IF_NOT_OK(this->GetFiles());
  RETURN_IF_NOT_OK(this->ParseUSPSData());
  RETURN_IF_NOT_OK(this->InitSampler());  // handle shake with sampler
  return Status::OK();
}

Status USPSOp::ParseUSPSData() {
  // USPS contains 2 files, usps and usps.t
  // training files contain 7291 train examples and testing files contain 2007 examples

  // check files and count data
  int64_t count = 0;
  RETURN_IF_NOT_OK(this->CountLines(&count));

  // create buffer
  // The image size of the USPS dataset is 16 x 16 x 1
  auto images_buffer = std::make_unique<char[]>(kUSPSImageSize * count);
  auto labels_buffer = std::make_unique<char[]>(count);
  if (images_buffer == nullptr || labels_buffer == nullptr) {
    MS_LOG(ERROR) << "Failed to allocate memory for USPS buffer.";
    RETURN_STATUS_UNEXPECTED("Failed to allocate memory for USPS buffer.");
  }

  int64_t current_index = 0;

  // read file
  if (use_train_) {
    std::ifstream train_file_reader;
    train_file_reader.open(train_path_.toString(), std::ios::in);
    CHECK_FAIL_RETURN_UNEXPECTED(
      train_file_reader.is_open(),
      "Invalid file, failed to open USPS train data file: " + train_path_.toString()
    );
    RETURN_IF_NOT_OK(ParseFile(train_file_reader, images_buffer, labels_buffer, &current_index));
    // Close the readers
    train_file_reader.close();
  }

  if (use_test_) {
    std::ifstream test_file_reader;
    test_file_reader.open(test_path_.toString(), std::ios::in);
    CHECK_FAIL_RETURN_UNEXPECTED(
      test_file_reader.is_open(),
      "Invalid file, failed to open USPS test data file: " + test_path_.toString()
    );
    RETURN_IF_NOT_OK(ParseFile(test_file_reader, images_buffer, labels_buffer, &current_index));
    // Close the readers
    test_file_reader.close();
  }

  // create tensor
  TensorShape image_tensor_shape = TensorShape({kUSPSImageHeight, kUSPSImageWidth, kUSPSImageChannel});
  for (int64_t index = 0; index != count; index++) {
    auto pixels = &images_buffer[index * kUSPSImageSize];
    std::shared_ptr<Tensor> image;
    RETURN_IF_NOT_OK(Tensor::CreateFromMemory(
      image_tensor_shape,
      data_schema_->column(0).type(),
      reinterpret_cast<unsigned char *>(pixels),
      &image)
    );
    image_label_pairs_.emplace_back(std::make_pair(image, labels_buffer[index]));
  }

  image_label_pairs_.shrink_to_fit();
  num_rows_ = image_label_pairs_.size();

  CHECK_FAIL_RETURN_UNEXPECTED(
    num_rows_ == count,
    "Invalid data, wrong number of data. Please check the data file."
  );

  CHECK_FAIL_RETURN_UNEXPECTED(
    num_rows_ != 0,
    "Invalid data, no valid data matching the USPSDataset. Please check the data file."
  );

  return Status::OK();
}

Status USPSOp::ParseFile(std::ifstream &file_reader,
                         std::unique_ptr<char[]> &images_buffer,
                         std::unique_ptr<char[]> &labels_buffer,
                         int64_t *current_index) {
  std::string line;
  while (std::getline(file_reader, line)) {
    if (!line.empty()) {
      RETURN_IF_NOT_OK(this->ParseLine(line, images_buffer, labels_buffer, current_index));
      (*current_index)++;
    }
  }

  return Status::OK();
}

Status USPSOp::ParseLine(std::string &line,
                         std::unique_ptr<char[]> &images_buffer,
                         std::unique_ptr<char[]> &labels_buffer,
                         int64_t *current_index) {
  auto label = &labels_buffer[*current_index];
  auto pixels = &images_buffer[(*current_index) * kUSPSImageSize];

  size_t pos = 0;
  int32_t split_num = 0;
  while ((pos = line.find(" ")) != std::string::npos) {
    split_num += 1;
    std::string item = line.substr(0, pos);

    if (split_num == 1) {
      label[0] = static_cast<uint8_t>(std::stoi(item)) - 1;
    }
    else {
      size_t split_pos = item.find(":");

      CHECK_FAIL_RETURN_UNEXPECTED(
        split_pos != std::string::npos,
        "Invalid data, USPS data file is corrupted."
      );

      CHECK_FAIL_RETURN_UNEXPECTED(
        std::stoi(item.substr(0, split_pos)) == (split_num - 1),
        "Invalid data, USPS data file is corrupted."
      );

      std::string pixel_str = item.substr(split_pos + 1, item.length()-split_pos);
      pixels[split_num - 2] = static_cast<uint8_t>((std::stof(pixel_str) + 1.0) / 2.0 * 255.0);
    }
    line.erase(0, pos + 1);
  }

  CHECK_FAIL_RETURN_UNEXPECTED(
    split_num == (kUSPSImageSize + 1),
    "Invalid data, USPS data file is corrupted."
  );

  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore