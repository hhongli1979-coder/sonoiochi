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
#include "minddata/dataset/engine/datasetops/source/sbu_op.h"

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

constexpr int64_t kSBUPairNum = 1000000;

SBUOp::Builder::Builder() : dir_(""), decode_(false), sampler_(nullptr), schema_(nullptr) {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  num_workers_ = cfg->num_parallel_workers();
  op_connector_size_ = cfg->op_connector_size();
}

Status SBUOp::Builder::SanityCheck() {
  Path dir(dir_);
  std::string err_msg;
  err_msg += dir.IsDirectory() == false
             ? "Invalid parameter, SBU path is invalid or not set, path: " + dir_ + ".\n"
             : "";
  err_msg += num_workers_ <= 0
             ? "Invalid parameter, num_parallel_workers must be greater than 0, but got " + std::to_string(num_workers_) + ".\n"
             : "";
  return err_msg.empty() ? Status::OK() : Status(StatusCode::kMDUnexpectedError, __LINE__, __FILE__, err_msg);
}

Status SBUOp::Builder::Build(std::shared_ptr<SBUOp> *ptr) {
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
      ColDescriptor("image", DataType(DataType::DE_UINT8), TensorImpl::kFlexible, 1)
    )
  );
  RETURN_IF_NOT_OK(
    schema_->AddColumn(
      ColDescriptor("caption", DataType(DataType::DE_UINT8), TensorImpl::kFlexible, 1)
    )
  );
  // build op
  *ptr = std::make_shared<SBUOp>(dir_, decode_, std::move(schema_), std::move(sampler_),
                                 num_workers_, op_connector_size_);
  return Status::OK();
}


SBUOp::SBUOp(const std::string folder_path, const bool &decode, std::unique_ptr<DataSchema> data_schema,
             std::shared_ptr<SamplerRT> sampler, int32_t num_workers, int32_t queue_size)
  : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
    folder_path_(folder_path),
    decode_(decode),
    url_path(""),
    caption_path(""),
    image_folder(""),
    data_schema_(std::move(data_schema)) {
  io_block_queues_.Init(num_workers, queue_size);
}

void SBUOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows:" << num_rows_ << "\nSBU Directory: " << folder_path_ << "\n\n";
  }
}

// Load 1 TensorRow (image,label) using 1 SBUPathCaptionPair.
Status SBUOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  SBUPathCaptionPair path_caption_pair = path_caption_pairs[row_id];
  Path path = path_caption_pair.first;

  std::shared_ptr<Tensor> image, caption;
  RETURN_IF_NOT_OK(ReadImageToTensor(path.toString(), &image));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(path_caption_pair.second, &caption));

  (*trow) = TensorRow(row_id, {std::move(image), std::move(caption)});
  trow->setPath({path.toString()});
  return Status::OK();
}

Status SBUOp::ReadImageToTensor(const std::string &path, std::shared_ptr<Tensor> *tensor) {
  RETURN_IF_NOT_OK(Tensor::CreateFromFile(path, tensor));
  if (decode_ == true) {
    Status rc = Decode(*tensor, tensor);
    if (rc.IsError()) {
      RETURN_STATUS_UNEXPECTED("Invalid data, failed to decode image: " + path);
    }
  }
  return Status::OK();
}

Status SBUOp::ComputeColMap() {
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

Status SBUOp::CountTotalRows(const std::string &dir, int64_t *count) {
  // the logic of counting the number of samples
  std::shared_ptr<SBUOp> op;
  RETURN_IF_NOT_OK(Builder().SetDir(dir).Build(&op));

  RETURN_IF_NOT_OK(op->ParseSBUData(count));

  return Status::OK();
}

Status SBUOp::LaunchThreadsAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Pipeline init failed, Execution tree not set.");
  }
  RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(
    tree_->LaunchWorkers(num_workers_, std::bind(&SBUOp::WorkerEntry, this, std::placeholders::_1), "", id())
  );
  TaskManager::FindMe()->Post();

  int64_t count;
  RETURN_IF_NOT_OK(this->ParseSBUData(&count));
  RETURN_IF_NOT_OK(this->InitSampler());  // handle shake with sampler
  return Status::OK();
}

Status SBUOp::ParseSBUData(int64_t *count) {
  const Path url_file_name("SBU_captioned_photo_dataset_urls.txt");
  const Path caption_file_name("SBU_captioned_photo_dataset_captions.txt");
  const Path image_folder_name("sbu_images");
  Path root_dir(folder_path_);

  url_path = root_dir / url_file_name;
  CHECK_FAIL_RETURN_UNEXPECTED(
    url_path.Exists() && !url_path.IsDirectory(),
    "Invalid file, failed to find SBU urls file: " + url_path.toString()
  );
  MS_LOG(INFO) << "SBU operator found urls file " << url_path.toString() << ".";

  caption_path = root_dir / caption_file_name;
  CHECK_FAIL_RETURN_UNEXPECTED(
    caption_path.Exists() && !caption_path.IsDirectory(),
    "Invalid file, failed to find SBU captions file: " + caption_path.toString()
  );
  MS_LOG(INFO) << "SBU operator found captions file " << caption_path.toString() << ".";

  image_folder = root_dir / image_folder_name;
  CHECK_FAIL_RETURN_UNEXPECTED(
    image_folder.Exists() && image_folder.IsDirectory(),
    "Invalid folder, failed to find SBU image folder: " + image_folder.toString()
  );
  MS_LOG(INFO) << "SBU operator found image folder " << image_folder.toString() << ".";

  std::ifstream url_file_reader;
  std::ifstream caption_file_reader;

  url_file_reader.open(url_path.toString(), std::ios::in);
  caption_file_reader.open(caption_path.toString(), std::ios::in);

  CHECK_FAIL_RETURN_UNEXPECTED(
    url_file_reader.is_open(),
    "Invalid file, failed to open SBU urls file: " + url_path.toString()
  );
  CHECK_FAIL_RETURN_UNEXPECTED(
    caption_file_reader.is_open(),
    "Invalid file, failed to open SBU captions file: " + caption_path.toString()
  );

  RETURN_IF_NOT_OK(this->GetAvailablePairs(url_file_reader, caption_file_reader, count));

  url_file_reader.close();
  caption_file_reader.close();

  return Status::OK();
}

Status SBUOp::GetAvailablePairs(std::ifstream &url_file_reader, std::ifstream &caption_file_reader, int64_t *count) {
  std::string url_line;
  std::string caption_line;
  int64_t line_num = 0;

  while (std::getline(url_file_reader, url_line) && std::getline(caption_file_reader, caption_line)) {
    CHECK_FAIL_RETURN_UNEXPECTED(
      !((url_line.empty() && !caption_line.empty()) || (!url_line.empty() && caption_line.empty())),
      "Invalid data, SBU urls or captions file is corrupted: " + url_path.toString() + " and " + caption_path.toString()
    );
    if (!url_line.empty() && !caption_line.empty()) {
      line_num++;
      RETURN_IF_NOT_OK(this->ParsePair(url_line, caption_line));
    }
  }
  CHECK_FAIL_RETURN_UNEXPECTED(
    line_num == kSBUPairNum,
    "Invalid data, SBU urls or captions file is corrupted: " + url_path.toString() + " " + caption_path.toString()
  );

  path_caption_pairs.shrink_to_fit();

  CHECK_FAIL_RETURN_UNEXPECTED(
    path_caption_pairs.size() > 0,
    "No valid images in " + image_folder.toString()
  );

  // base field of RandomAccessOp
  num_rows_ = path_caption_pairs.size();
  *count = path_caption_pairs.size();

  return Status::OK();
}

Status SBUOp::ParsePair(const std::string &url, const std::string &caption) {
  std::string image_name = url.substr(23, std::string::npos);
  RETURN_IF_NOT_OK(this->ReplaceAll(image_name, "/", "_"));

  Path image_path = image_folder / Path(image_name);
  if (image_path.Exists() && !image_path.IsDirectory()) {
    // rstrip caption like PyTorch
    path_caption_pairs.emplace_back(std::make_pair(image_path, caption.substr(0, caption.find_last_not_of(" ") + 1)));
  }

  return Status::OK();
}

Status SBUOp::ReplaceAll(std::string &str, const std::string &from, const std::string &to) {
  size_t pos = 0;
  while ((pos = str.find(from, pos)) != std::string::npos) {
    str.replace(pos, from.length(), to);
    pos += to.length();
  }
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore