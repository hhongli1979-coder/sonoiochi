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
 #include "minddata/dataset/engine/datasetops/source/stl10_op.h"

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
const int32_t kSTLImageRows = 96;
const int32_t kSTLImageCols = 96;
const int32_t kSTLImageChannel = 3;
const int32_t kSTLImageSize = kSTLImageRows * kSTLImageCols * kSTLImageChannel;

STL10Op::Builder::Builder() : builder_sampler_(nullptr), builder_usage_("") {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  builder_num_workers_ = cfg->num_parallel_workers();
  builder_op_connector_size_ = cfg->op_connector_size();
}

Status STL10Op::Builder::Build(std::shared_ptr<STL10Op> *ptr) {
  RETURN_IF_NOT_OK(SanityCheck());
  if (builder_sampler_ == nullptr) {
    const int64_t num_samples = 0;
    const int64_t start_index = 0;
    builder_sampler_ = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  }
  builder_schema_ = std::make_unique<DataSchema>();
  RETURN_IF_NOT_OK(
    builder_schema_->AddColumn(ColDescriptor("image", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)));
  TensorShape scalar = TensorShape::CreateScalar();
  RETURN_IF_NOT_OK(builder_schema_->AddColumn(
    ColDescriptor("label", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar)));
  *ptr = std::make_shared<STL10Op>(builder_usage_, builder_num_workers_, builder_dir_, builder_op_connector_size_,
                                   std::move(builder_schema_), std::move(builder_sampler_));
  return Status::OK();
}

Status STL10Op::Builder::SanityCheck() {
  const std::set<std::string> valid = {"test", "train", "unlabeled", "train+unlabeled", "all", ""};
  Path dir(builder_dir_);
  std::string err_msg;
  err_msg += dir.IsDirectory() == false
               ? "Invalid parameter, STL10 path is invalid or not set, path: " + builder_dir_ + ".\n"
               : "";
  err_msg += builder_num_workers_ <= 0 ? "Invalid parameter, num_parallel_workers must be greater than 0, but got " +
                                           std::to_string(builder_num_workers_) + ".\n"
                                       : "";
  err_msg += valid.find(builder_usage_) == valid.end()
               ? "Invalid parameter, usage must be 'train','test' or 'all', but got " + builder_usage_ + ".\n"
               : "";
  return err_msg.empty() ? Status::OK() : Status(StatusCode::kMDUnexpectedError, __LINE__, __FILE__, err_msg);
}


Status STL10Op::LaunchThreadsAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Pipeline init failed, Execution tree not set.");
  }
  RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(
    tree_->LaunchWorkers(num_workers_, std::bind(&STL10Op::WorkerEntry, this, std::placeholders::_1), "", id()));
  TaskManager::FindMe()->Post();
  // The order of the following 2 functions must not be changed!
  RETURN_IF_NOT_OK(this->WalkAllFiles());
  RETURN_IF_NOT_OK(this->ParseSTLData());  // Parse stl10 data and get num rows, blocking
  RETURN_IF_NOT_OK(this->InitSampler());   // Pass numRows to Sampler

  return Status::OK();
}

Status STL10Op::WalkAllFiles() {
   const std::string kExtension = ".bin";
   const std::string kPrefix_train = "train";
   const std::string kPrefix_test = "test";
   const std::string kPrefix_unlabeled = "unlabeled";

  Path dir_path(folder_path_);  
  auto dir_it = Path::DirIterator::OpenDirectory(&dir_path);
  std::string prefix;

  if (usage_ == "train" || usage_ == "test") {
    prefix = (usage_ == "test" ? kPrefix_test : kPrefix_train);
    if (dir_it != nullptr) {
      while (dir_it->hasNext()) {
        Path file = dir_it->next();
        std::string fname = file.Basename();  // name of the file
        if ((fname.find(prefix + "_X") != std::string::npos) && (fname.find(kExtension) != std::string::npos)) {
          image_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 operator found image file at " << fname << ".";
        } else if ((fname.find(prefix + "_y") != std::string::npos) && (fname.find(kExtension) != std::string::npos)) {
          label_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 Operator found label file at " << fname << ".";
        }
      }
    } else {
      MS_LOG(WARNING) << "STL10 operator unable to open directory " << dir_path.toString() << ".";
    }

    std::sort(image_names_.begin(), image_names_.end());
    std::sort(label_names_.begin(), label_names_.end());

    CHECK_FAIL_RETURN_UNEXPECTED(image_names_.size() == label_names_.size(),
                                 "Invalid data, num of images does not equal to num of labels.");
    CHECK_FAIL_RETURN_UNEXPECTED(image_names_.size() == 1,
                                 "failed to find STL10 " + usage_ + " data file");
    CHECK_FAIL_RETURN_UNEXPECTED(label_names_.size() == 1,
                                 "Invalid data, the label file for stl10 " + usage_ + " data file is not 1.");

   } 
  else if (usage_ == "unlabeled") {
      if (dir_it != nullptr) {
        while (dir_it->hasNext()) {
          Path file = dir_it->next();
          std::string fname = file.Basename();  // name of the file
          if ((fname.find(kPrefix_unlabeled + "_X") != std::string::npos) && (fname.find(kExtension) != std::string::npos)) {
            image_names_.push_back(file.toString());
            MS_LOG(INFO) << "STL10 operator found unlabedled image file at " << fname << ".";
          }
        }
      } else {
        MS_LOG(WARNING) << "STL10 operator unable to open directory " << dir_path.toString() << ".";
      }

      CHECK_FAIL_RETURN_UNEXPECTED(image_names_.size() == 1,
                                   "failed to find STL10 unlabeled data file");
      CHECK_FAIL_RETURN_UNEXPECTED(label_names_.size() == 0,
                                   "Invalid data, found the label file for stl10 unlabeled data file.");

      std::sort(image_names_.begin(), image_names_.end());
  }
  else if (usage_ == "train+unlabeled") {
     if (dir_it != nullptr) {
      while (dir_it->hasNext()) {
        Path file = dir_it->next();
        std::string fname = file.Basename();  // name of the file
        if ((fname.find(kPrefix_train + "_X") != std::string::npos) && (fname.find(kExtension) != std::string::npos)) {
          image_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 operator found image file at " << fname << ".";
        } else if ((fname.find(kPrefix_train + "_y") != std::string::npos) &&
                   (fname.find(kExtension) != std::string::npos)) {
          label_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 Operator found label file at " << fname << ".";
        } else if ((fname.find(kPrefix_unlabeled + "_X") != std::string::npos) &&
                   (fname.find(kExtension) != std::string::npos)) {
          image_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 operator found unlabedled image file at " << fname << ".";
        }
      }
     } else {
       MS_LOG(WARNING) << "STL10 operator unable to open directory " << dir_path.toString() << ".";     
     }

     CHECK_FAIL_RETURN_UNEXPECTED(image_names_.size() == 2,
                                  "Invalid data, the 'train+unlabeled' data file found for stl10 is not 2.");
     CHECK_FAIL_RETURN_UNEXPECTED(label_names_.size() == 1,
                                  "Invalid data, the label file for stl10 'train+unlabeled' data file is not 1.");

     std::sort(image_names_.begin(), image_names_.end());   // unlabeled_X.bin will be the last
     std::sort(label_names_.begin(), label_names_.end());   // will only contain train_y.bin
  }
  else if (usage_ == "all") {
     if (dir_it != nullptr) {
      while (dir_it->hasNext()) {
        Path file = dir_it->next();
        std::string fname = file.Basename();  // name of the file
        if ((fname.find(kPrefix_train + "_X") != std::string::npos) && (fname.find(kExtension) != std::string::npos)) {
          image_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 operator found image file at " << fname << ".";
        } else if ((fname.find(kPrefix_train + "_y") != std::string::npos) &&
                   (fname.find(kExtension) != std::string::npos)) {
          label_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 Operator found label file at " << fname << ".";
        } 
        if ((fname.find(kPrefix_test + "_X") != std::string::npos) && (fname.find(kExtension) != std::string::npos)) {
          image_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 operator found image file at " << fname << ".";
        } else if ((fname.find(kPrefix_test + "_y") != std::string::npos) &&
                   (fname.find(kExtension) != std::string::npos)) {
          label_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 Operator found label file at " << fname << ".";
        } else if ((fname.find(kPrefix_unlabeled + "_X") != std::string::npos) &&
                   (fname.find(kExtension) != std::string::npos)) {
          image_names_.push_back(file.toString());
          MS_LOG(INFO) << "STL10 operator found unlabedled image file at " << fname << ".";
        }
      }
     } else {
       MS_LOG(WARNING) << "STL10 operator unable to open directory " << dir_path.toString() << ".";     
     }

     CHECK_FAIL_RETURN_UNEXPECTED(image_names_.size() == 3,
                                  "Invalid data, the 'all' data file found for stl10 is not 3.");
     CHECK_FAIL_RETURN_UNEXPECTED(label_names_.size() == 2,
                                  "Invalid data, the label file for stl10 'all' data file is not 2.");

     std::sort(image_names_.begin(), image_names_.end());   // unlabeled_X.bin will be the last
     std::sort(label_names_.begin(), label_names_.end());   

  }

  return Status::OK();
}

Status STL10Op::ParseSTLData() {
  // STL10 contains 5 files, *_X.bin are image files, *_y.bin are labels
  // training files contain 5k images and testing files contain 8K examples
  // unlabeled file contain 10k images and they DO NOT have labels (i.e. no "unlabeled_y.bin" file)
  for (size_t i = 0; i < image_names_.size(); ++i) {
    std::ifstream image_reader, label_reader;
    if (image_names_[i].find("unlabeled") == std::string::npos) {
      image_reader.open(image_names_[i], std::ios::binary);
      label_reader.open(label_names_[i], std::ios::binary);

      Status s = ReadImageAndLabel(&image_reader, &label_reader, i);
      // Close the readers
      image_reader.close();
      label_reader.close();
      
      RETURN_IF_NOT_OK(s);
    } else {  // unlabeled data -> no labels
      image_reader.open(image_names_[i], std::ios::binary);

      Status s = ReadImageAndLabel(&image_reader, NULL, i);
      // Close the readers
      image_reader.close();

      RETURN_IF_NOT_OK(s);
    }

  }
  STL10_image_label_pairs_.shrink_to_fit();
  num_rows_ = STL10_image_label_pairs_.size();
  if (num_rows_ == 0) {
    RETURN_STATUS_UNEXPECTED(
      "Invalid data, no valid data matching the dataset API STL10Dataset. Please check file path or dataset API.");
  }

  return Status::OK();
}

Status STL10Op::ReadImageAndLabel(std::ifstream *image_reader, std::ifstream *label_reader, size_t index) {
  uint32_t num_images = 0, num_labels = 0;

  Path image_path(image_names_[index]);
  if(image_path.Basename().find("train") != std::string::npos){
    num_images = 5000;
    num_labels = 5000;
  }
  else if(image_path.Basename().find("test") != std::string::npos){
    num_images = 8000;
    num_labels = 8000;
  }
  else if(image_path.Basename().find("unlabeled") != std::string::npos){
    num_images = 100000;
    num_labels = 100000;
  }

  int64_t size = kSTLImageSize;

  if (num_labels != 100000) {        // has labels

    auto images_buf = std::make_unique<char[]>(size * num_images);
    auto labels_buf = std::make_unique<char[]>(num_images);
    if (images_buf == nullptr || labels_buf == nullptr) {
      std::string err_msg = "Failed to allocate memory for STL10 buffer.";
      MS_LOG(ERROR) << err_msg.c_str();
      RETURN_STATUS_UNEXPECTED(err_msg);
    }
    (void)image_reader->read(images_buf.get(), size * num_images);
    if (image_reader->fail()) {
      RETURN_STATUS_UNEXPECTED("Invalid file, failed to read image: " + image_names_[index] +
                               ", size:" + std::to_string(size * num_images));
    }
    (void)label_reader->read(labels_buf.get(), num_images);
    if (label_reader->fail()) {
      RETURN_STATUS_UNEXPECTED("Invalid file, failed to read label:" + label_names_[index] +
                               ", size: " + std::to_string(num_images));
    }

    for (int64_t j = 0; j < num_images; j++) {
      // 1. process LABELS
      int32_t label = labels_buf[j] - 1;

      // 2. process IMAGES
      std::shared_ptr<Tensor> image_tensor;
      RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({kSTLImageRows, kSTLImageCols, kSTLImageChannel}),
                                           data_schema_->column(0).type(), &image_tensor));

      auto iter = image_tensor->begin<uint8_t>();
      uint64_t total_pix = kSTLImageRows * kSTLImageCols;
        // stl10: column major order
      for (int count = 0, pix = 0; count < total_pix; count++) {
        if (count % kSTLImageRows == 0) pix = count / kSTLImageRows;

        for (int ch = 0; ch < kSTLImageChannel; ch++) {
          *iter = images_buf[j * size + ch * total_pix + pix];
          iter++;
        }
        pix += kSTLImageRows;
      }

      STL10_image_label_pairs_.emplace_back(std::make_pair(image_tensor, label));
      image_path_.push_back(image_names_[index]);
      label_path_.push_back(label_names_[index]);
    }    

  } else {                          // no labels
    auto images_buf = std::make_unique<char[]>(size * num_images);
    // no labels_buf

    if (images_buf == nullptr) {
      std::string err_msg = "Failed to allocate memory for STL10 buffer.";
      MS_LOG(ERROR) << err_msg.c_str();
      RETURN_STATUS_UNEXPECTED(err_msg);
    }
    (void)image_reader->read(images_buf.get(), size * num_images);
    if (image_reader->fail()) {
      RETURN_STATUS_UNEXPECTED("Invalid file, failed to read image: " + image_names_[index] +
                               ", size:" + std::to_string(size * num_images));
    }

    for (int64_t j = 0; j < num_images; j++) {
      // 1. process LABELS -> fill the unlabeled data with label=-1
      int32_t label = -1;

      // 2. process IMAGES
      std::shared_ptr<Tensor> image_tensor;
      RETURN_IF_NOT_OK(Tensor::CreateEmpty(TensorShape({kSTLImageRows, kSTLImageCols, kSTLImageChannel}),
                                           data_schema_->column(0).type(), &image_tensor));

      auto iter = image_tensor->begin<uint8_t>();
      uint64_t total_pix = kSTLImageRows * kSTLImageCols;
      // stl10: column major order
      for (int count = 0, pix = 0; count < total_pix; count++) {
        if (count % kSTLImageRows == 0) pix = count / kSTLImageRows;

        for (int ch = 0; ch < kSTLImageChannel; ch++) {
          *iter = images_buf[j * size + ch * total_pix + pix];
          *iter++;
        }
        pix += kSTLImageRows;
      }
      STL10_image_label_pairs_.emplace_back(std::make_pair(image_tensor, label));
      image_path_.push_back(image_names_[index]);
      label_path_.push_back("no_label");
    }    
  }

  return Status::OK();
}


STL10Op::STL10Op(const std::string &usage, int32_t num_workers, std::string folder_path, int32_t queue_size,
                 std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler)
    : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
      usage_(usage),
      folder_path_(folder_path),
      image_path_({}),
      label_path_({}),
      data_schema_(std::move(data_schema)) {
  io_block_queues_.Init(num_workers, queue_size);
}


void STL10Op::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows:" << num_rows_ << "\nSTL10 Directory: " << folder_path_ << "\n\n";
  }
}

Status STL10Op::CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count) {
  // the logic of counting the number of samples is copied from ParseSTLData()
  std::shared_ptr<STL10Op> op;
  *count = 0;
  RETURN_IF_NOT_OK(Builder().SetDir(dir).SetUsage(usage).Build(&op));

  RETURN_IF_NOT_OK(op->WalkAllFiles());

  uint64_t num_stl10_records;

  if (usage == "train" || usage == "test") {
    num_stl10_records = (usage == "train" ? 5000 : 8000);

    CHECK_FAIL_RETURN_UNEXPECTED(op->image_names_.size() == 1, "Invalid data, the " + usage  + " data file found for stl10 is not 1.");
    CHECK_FAIL_RETURN_UNEXPECTED(op->label_names_.size() == 1, "Invalid data, the label file for stl10 " + usage + " data file is not 1.");
    
    std::string image_file = op->image_names_[0];
    std::string label_file = op->label_names_[0];

    Path image_file_path(image_file);
    Path label_file_path(label_file);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path.Exists() && !image_file_path.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file);
    CHECK_FAIL_RETURN_UNEXPECTED(label_file_path.Exists() && !label_file_path.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + label_file);

    std::ifstream in_image(image_file, std::ios::binary);
    std::ifstream in_label(label_file, std::ios::binary);

    CHECK_FAIL_RETURN_UNEXPECTED(in_image.is_open(), "Invalid file, failed to open stl10 file: " + image_file);
    CHECK_FAIL_RETURN_UNEXPECTED(in_label.is_open(), "Invalid file, failed to open stl10 file: " + label_file);
  }
  else if (usage == "unlabeled") {
    num_stl10_records = 100000;

    CHECK_FAIL_RETURN_UNEXPECTED(op->image_names_.size() == 1, "Invalid data, the " + usage + " data file found for stl10 is not 1.");
    CHECK_FAIL_RETURN_UNEXPECTED(op->label_names_.size() == 0, "Invalid data, found the label file for stl10 unlabeled data file.");

    std::string image_file = op->image_names_[0];

    Path image_file_path(image_file);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path.Exists() && !image_file_path.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file);

    std::ifstream in_image(image_file, std::ios::binary);

    CHECK_FAIL_RETURN_UNEXPECTED(in_image.is_open(), "Invalid file, failed to open stl10 file: " + image_file);
  }
  else if (usage == "train+unlabeled") {
    num_stl10_records = 105000;

    CHECK_FAIL_RETURN_UNEXPECTED(op->image_names_.size() == 2,
                                 "Invalid data, the " + usage + " data file found for stl10 is not 2.");
    CHECK_FAIL_RETURN_UNEXPECTED(op->label_names_.size() == 1, "Invalid data, the label file for stl10 " + usage + " data file is not 1.");

    std::string image_file_train = op->image_names_[0];
    std::string image_file_unlabeled = op->image_names_[1];
    std::string label_file = op->label_names_[0];

    Path image_file_path_train(image_file_train);
    Path image_file_path_unlabeled(image_file_unlabeled);
    Path label_file_path(label_file);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path_train.Exists() && !image_file_path_train.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file_train);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path_unlabeled.Exists() && !image_file_path_unlabeled.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file_unlabeled);
    CHECK_FAIL_RETURN_UNEXPECTED(label_file_path.Exists() && !label_file_path.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + label_file);

    std::ifstream in_image_train(image_file_train, std::ios::binary);
    std::ifstream in_image_unlabeled(image_file_unlabeled, std::ios::binary);
    std::ifstream in_label(label_file, std::ios::binary);

    CHECK_FAIL_RETURN_UNEXPECTED(in_image_unlabeled.is_open(), "Invalid file, failed to open stl10 file: " + image_file_unlabeled);
    CHECK_FAIL_RETURN_UNEXPECTED(in_image_train.is_open(), "Invalid file, failed to open stl10 file: " + image_file_train);
    CHECK_FAIL_RETURN_UNEXPECTED(in_label.is_open(), "Invalid file, failed to open stl10 file: " + label_file);
  }
  else if(usage == "all"){
    num_stl10_records = 113000;

    CHECK_FAIL_RETURN_UNEXPECTED(op->image_names_.size() == 3,
                                 "Invalid data, the " + usage + " data file found for stl10 is not 3.");
    CHECK_FAIL_RETURN_UNEXPECTED(op->label_names_.size() == 2, "Invalid data, the label file for stl10 " + usage + " data file is not 2.");

    std::string image_file_test = op->image_names_[0];
    std::string image_file_train = op->image_names_[1];
    std::string image_file_unlabeled = op->image_names_[2];
    std::string label_file_test = op->label_names_[0];
    std::string label_file_train = op->label_names_[1];

    Path image_file_path_train(image_file_train);
    Path image_file_path_test(image_file_test);
    Path image_file_path_unlabeled(image_file_unlabeled);
    Path label_file_path_train(label_file_train);
    Path label_file_path_test(label_file_test);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path_train.Exists() && !image_file_path_train.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file_train);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path_test.Exists() && !image_file_path_test.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file_test);
    CHECK_FAIL_RETURN_UNEXPECTED(image_file_path_unlabeled.Exists() && !image_file_path_unlabeled.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + image_file_unlabeled);
    CHECK_FAIL_RETURN_UNEXPECTED(label_file_path_train.Exists() && !label_file_path_train.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + label_file_train);
    CHECK_FAIL_RETURN_UNEXPECTED(label_file_path_test.Exists() && !label_file_path_test.IsDirectory(),
                                 "Invalid file, failed to open stl10 file: " + label_file_test);

    std::ifstream in_image_train(image_file_train, std::ios::binary);
    std::ifstream in_image_test(image_file_test, std::ios::binary);
    std::ifstream in_image_unlabeled(image_file_unlabeled, std::ios::binary);
    std::ifstream in_label_train(label_file_train, std::ios::binary);
    std::ifstream in_label_test(label_file_test, std::ios::binary);

    CHECK_FAIL_RETURN_UNEXPECTED(in_image_train.is_open(), "Invalid file, failed to open stl10 file: " + image_file_train);
    CHECK_FAIL_RETURN_UNEXPECTED(in_image_unlabeled.is_open(), "Invalid file, failed to open stl10 file: " + image_file_unlabeled);
    CHECK_FAIL_RETURN_UNEXPECTED(in_image_test.is_open(), "Invalid file, failed to open stl10 file: " + image_file_test);
    CHECK_FAIL_RETURN_UNEXPECTED(in_label_train.is_open(), "Invalid file, failed to open stl10 file: " + label_file_train);
    CHECK_FAIL_RETURN_UNEXPECTED(in_label_test.is_open(), "Invalid file, failed to open stl10 file: " + label_file_test);

  } 
  *count = *count + num_stl10_records;

  return Status::OK();
}

Status STL10Op::ComputeColMap() {
  // set the column name map (base class field)
  if (column_name_id_map_.empty()) {
    for (uint32_t i = 0; i < data_schema_->NumColumns(); ++i) {
      column_name_id_map_[data_schema_->column(i).name()] = i;
    }
  } else {
    MS_LOG(WARNING) << "Column name map is already set!";
  }
  return Status::OK();
}

Status STL10Op::LoadTensorRow(row_id_type index, TensorRow *trow) {
  std::pair<std::shared_ptr<Tensor>, int32_t> stl10_pair = STL10_image_label_pairs_[index];
  std::shared_ptr<Tensor> image, label;
  // make a copy of cached tensor
  RETURN_IF_NOT_OK(Tensor::CreateFromTensor(stl10_pair.first, &image));
  RETURN_IF_NOT_OK(Tensor::CreateScalar(stl10_pair.second, &label));

  (*trow) = TensorRow(index, {std::move(image), std::move(label)});
  trow->setPath({image_path_[index], label_path_[index]});

  return Status::OK();
}


} // namespace dataset
} // namespace mindspore