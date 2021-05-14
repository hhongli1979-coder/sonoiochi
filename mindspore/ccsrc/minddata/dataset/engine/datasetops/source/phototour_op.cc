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
#include "minddata/dataset/engine/datasetops/source/phototour_op.h"

#include <fstream>
#include <iomanip>
#include <set>

#include "utils/ms_utils.h"
#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/db_connector.h"
#include "minddata/dataset/engine/execution_tree.h"

namespace mindspore {
namespace dataset {

const uint32_t kPatchNumPerRow = 16;
const uint32_t kPatchNumPerCol = 16;
const uint32_t kColPerPatch = 64;
const uint32_t kRowPerPatch = 64;


const std::map<std::string, float> kMean = {
        {"notredame", 0.4854},
        {"yosemite", 0.4844},
        {"liberty", 0.4437},
        {"notredame_harris", 0.4854},
        {"yosemite_harris", 0.4844},
        {"liberty_harris", 0.4437},
};

const std::map<std::string, float> kStds = {
        {"notredame", 0.1864},
        {"yosemite", 0.1818},
        {"liberty", 0.2019},
        {"notredame_harris", 0.1864}, 
        {"yosemite_harris", 0.1818}, 
        {"liberty_harris", 0.2019},
};

const std::map<std::string, int> kLens = {
        {"notredame", 468159},
        {"yosemite", 633587},
        {"liberty", 450092},
        {"liberty_harris", 379587}, 
        {"yosemite_harris", 450912}, 
        {"notredame_harris", 325295},
};
const std::string kImageExt = "bmp";
const std::string kInfoFile = "info.txt";
const std::string kMatchesFiles = "m50_100000_100000_0.txt";
const std::map<std::string, bool> kTrain = {
        {"train", true},
        {"test", false}
};


PhototourOp::Builder::Builder() : builder_sampler_(nullptr), builder_dir_(""), builder_name_(""), builder_usage_("") {
  std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
  builder_num_workers_ = cfg->num_parallel_workers();
  builder_rows_per_buffer_ = cfg->rows_per_buffer();
  builder_op_connector_size_ = cfg->op_connector_size();
}

Status PhototourOp::Builder::Build(std::shared_ptr<PhototourOp> *ptr) {
  RETURN_IF_NOT_OK(SanityCheck());
  if (builder_sampler_ == nullptr) {
    const int64_t num_samples = 0;
    const int64_t start_index = 0;
    builder_sampler_ = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
  }
  builder_schema_ = std::make_unique<DataSchema>();
  if(builder_usage_ == "train"){
    RETURN_IF_NOT_OK(
    builder_schema_->AddColumn(ColDescriptor("image", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)));
  }else{
    RETURN_IF_NOT_OK(
    builder_schema_->AddColumn(ColDescriptor("image1", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)));
    RETURN_IF_NOT_OK(
      builder_schema_->AddColumn(ColDescriptor("image2", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)));
    TensorShape scalar = TensorShape::CreateScalar();
    RETURN_IF_NOT_OK(builder_schema_->AddColumn(
      ColDescriptor("label", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar)));
  }
  
  *ptr = std::make_shared<PhototourOp>(builder_dir_, builder_name_, builder_usage_, builder_num_workers_, builder_rows_per_buffer_,
                                   builder_op_connector_size_, std::move(builder_schema_), std::move(builder_sampler_));
  return Status::OK();
}

Status PhototourOp::Builder::SanityCheck() {
  const std::set<std::string> valid = {"test", "train"};
  const std::set<std::string> valid_name = {"notredame", "yosemite", "liberty", "notredame_harris", "yosemite_harris", "liberty_harris"};
  Path dir(builder_dir_);
  std::string err_msg;
  err_msg += dir.IsDirectory() == false
               ? "Invalid parameter, Phototour path is invalid or not set, path: " + builder_dir_ + ".\n"
               : "";
  err_msg += builder_num_workers_ <= 0 ? "Invalid parameter, num_parallel_workers must be greater than 0, but got " +
                                           std::to_string(builder_num_workers_) + ".\n"
                                       : "";
  err_msg += valid.find(builder_usage_) == valid.end()
               ? "Invalid parameter, usage must be 'train' or 'test', but got " + builder_usage_ + ".\n"
               : "";
  err_msg += valid_name.find(builder_name_) == valid.end()
               ? "Invalid parameter, name must be 'notredame', 'yosemite', 'liberty', 'notredame_harris', 'yosemite_harris', 'liberty_harris', but got " + builder_name_ + ".\n"
               : "";
  return err_msg.empty() ? Status::OK() : Status(StatusCode::kMDUnexpectedError, __LINE__, __FILE__, err_msg);
}

PhototourOp::PhototourOp(const std::string &datasetDir, const std::string &name, const std::string &usage,
                        int32_t num_workers, int32_t rows_per_buffer,
                        int32_t queue_size, std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler)
    : ParallelOp(num_workers, queue_size, std::move(sampler)),
      dataset_dir_(datasetDir), 
      name_(name), 
      usage_(usage), 
      buf_cnt_(0),
      row_cnt_(0),
      rows_per_buffer_(rows_per_buffer),
      data_schema_(std::move(data_schema)),
      image_names_({}),
      matches_({}),
      labels_({}) {
  io_block_queues_.Init(num_workers, queue_size);
  chosen_dataset_folder_path_ = cv::utils::fs::join(dataset_dir_, name_);
  train_ = kTrain.at(usage_);
}

Status PhototourOp::TraversalSampleIds(const std::shared_ptr<Tensor> &sample_ids, std::vector<int64_t> *keys) {
  for (auto itr = sample_ids->begin<int64_t>(); itr != sample_ids->end<int64_t>(); ++itr) {
    if ((*itr) >= num_rows_) continue;  // index out of bound, skipping
    keys->push_back(*itr);
    row_cnt_++;
    if (row_cnt_ % rows_per_buffer_ == 0) {
      RETURN_IF_NOT_OK(io_block_queues_[buf_cnt_++ % num_workers_]->Add(
        std::make_unique<IOBlock>(IOBlock(*keys, IOBlock::kDeIoBlockNone))));
      keys->clear();
    }
  }
  return Status::OK();
}

// functor that contains the main logic of MNIST op
Status PhototourOp::operator()() {
  RETURN_IF_NOT_OK(LaunchThreadsAndInitOp());
  std::unique_ptr<DataBuffer> sampler_buffer;
  RETURN_IF_NOT_OK(sampler_->GetNextSample(&sampler_buffer));
  while (true) {  // each iterator is 1 epoch
    std::vector<int64_t> keys;
    keys.reserve(rows_per_buffer_);
    while (sampler_buffer->eoe() == false) {
      std::shared_ptr<Tensor> sample_ids;
      RETURN_IF_NOT_OK(sampler_buffer->GetTensor(&sample_ids, 0, 0));
      if (sample_ids->type() != DataType(DataType::DE_INT64)) {
        RETURN_STATUS_UNEXPECTED("Invalid parameter, data type of Sampler Tensor isn't int64, got " +
                                 sample_ids->type().ToString());
      }
      RETURN_IF_NOT_OK(TraversalSampleIds(sample_ids, &keys));
      RETURN_IF_NOT_OK(sampler_->GetNextSample(&sampler_buffer));
    }
    if (keys.empty() == false) {
      RETURN_IF_NOT_OK(io_block_queues_[(buf_cnt_++) % num_workers_]->Add(
        std::make_unique<IOBlock>(IOBlock(keys, IOBlock::kDeIoBlockNone))));
    }
    if (IsLastIteration()) {
      RETURN_IF_NOT_OK(
        io_block_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(IOBlock::kDeIoBlockFlagEoe)));
      RETURN_IF_NOT_OK(
        io_block_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(IOBlock::kDeIoBlockFlagEof)));
      for (int32_t i = 0; i < num_workers_; ++i) {
        RETURN_IF_NOT_OK(
          io_block_queues_[i]->Add(std::make_unique<IOBlock>(std::vector<int64_t>(), IOBlock::kDeIoBlockNone)));
      }
      return Status::OK();
    } else {
      RETURN_IF_NOT_OK(
        io_block_queues_[(buf_cnt_++) % num_workers_]->Add(std::make_unique<IOBlock>(IOBlock::kDeIoBlockFlagEoe)));
    }

    if (epoch_sync_flag_) {
      // If epoch_sync_flag_ is set, then master thread sleeps until all the worker threads have finished their job for
      // the current epoch.
      RETURN_IF_NOT_OK(WaitForWorkers());
    }
    // If not the last repeat, self-reset and go to loop again.
    if (!IsLastIteration()) {
      RETURN_IF_NOT_OK(Reset());
      RETURN_IF_NOT_OK(sampler_->GetNextSample(&sampler_buffer));
    }
    UpdateRepeatAndEpochCounter();
  }
}

// contains the logic of pulling a IOBlock from IOBlockQueue, load a buffer and push the buffer to out_connector_
Status PhototourOp::WorkerEntry(int32_t worker_id) {
  TaskManager::FindMe()->Post();
  int64_t buffer_id = worker_id;
  std::unique_ptr<IOBlock> iOBlock;
  RETURN_IF_NOT_OK(io_block_queues_[worker_id]->PopFront(&iOBlock));
  while (iOBlock != nullptr) {
    if (iOBlock->wait() == true) {
      // Sync io_block is a signal that master thread wants us to pause and sync with other workers.
      // The last guy who comes to this sync point should reset the counter and wake up the master thread.
      if (++num_workers_paused_ == num_workers_) {
        wait_for_workers_post_.Set();
      }
    } else if (iOBlock->eoe() == true) {
      RETURN_IF_NOT_OK(out_connector_->Add(worker_id, std::make_unique<DataBuffer>(0, DataBuffer::kDeBFlagEOE)));
      buffer_id = worker_id;
    } else if (iOBlock->eof() == true) {
      RETURN_IF_NOT_OK(out_connector_->Add(worker_id, std::make_unique<DataBuffer>(0, DataBuffer::kDeBFlagEOF)));
    } else {
      std::vector<int64_t> keys;
      RETURN_IF_NOT_OK(iOBlock->GetKeys(&keys));
      if (keys.empty() == true) return Status::OK();  // empty key is a quit signal for workers
      std::unique_ptr<DataBuffer> db = std::make_unique<DataBuffer>(buffer_id, DataBuffer::kDeBFlagNone);
      RETURN_IF_NOT_OK(LoadBuffer(keys, &db));
      RETURN_IF_NOT_OK(out_connector_->Add(worker_id, std::move(db)));
      buffer_id += num_workers_;
    }
    RETURN_IF_NOT_OK(io_block_queues_[worker_id]->PopFront(&iOBlock));
  }
  RETURN_STATUS_UNEXPECTED("Unexpected nullptr received in worker.");
}

// Load 1 TensorRow (image,label) using 1 MnistLabelPair.
Status PhototourOp::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
  if(train_){
    std::shared_ptr<Tensor> image;
    // make a copy of cached tensor
    RETURN_IF_NOT_OK(GetPhototourDataTensor(row_id, &image));
    (*trow) = TensorRow(row_id, {std::move(image)});
    trow->setPath({image_names_[row_id / (kPatchNumPerRow * kPatchNumPerCol)], std::to_string(row_id % (kPatchNumPerRow * kPatchNumPerCol))});
  
  }else{
    std::shared_ptr<Tensor> image1, image2, label;
    // make a copy of cached tensor
    uint32_t row1 = std::get<0>(matches_[row_id]);
    uint32_t row2 = std::get<1>(matches_[row_id]);

    RETURN_IF_NOT_OK(GetPhototourDataTensor(row1, &image1));
    RETURN_IF_NOT_OK(GetPhototourDataTensor(row2, &image2));
    RETURN_IF_NOT_OK(Tensor::CreateScalar(std::get<2>(matches_[row_id]), &label));
    (*trow) = TensorRow(row_id, {std::move(image1), std::move(image2), std::move(label)});
    trow->setPath({image_names_[row1 / (kPatchNumPerRow * kPatchNumPerCol)], std::to_string(row1 % (kPatchNumPerRow * kPatchNumPerCol)),
              image_names_[row2 / (kPatchNumPerRow * kPatchNumPerCol)], std::to_string(row2 % (kPatchNumPerRow * kPatchNumPerCol))});
  
  }
  

  return Status::OK();
}

// Looping over LoadTensorRow to make 1 DataBuffer. 1 function call produces 1 buffer
Status PhototourOp::LoadBuffer(const std::vector<int64_t> &keys, std::unique_ptr<DataBuffer> *db) {
  std::unique_ptr<TensorQTable> deq = std::make_unique<TensorQTable>();
  TensorRow trow;
  for (const int64_t &key : keys) {
    RETURN_IF_NOT_OK(this->LoadTensorRow(key, &trow));
    deq->push_back(std::move(trow));
  }
  (*db)->set_tensor_table(std::move(deq));
  return Status::OK();
}

void PhototourOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    ParallelOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    out << "\nNumber of rows:" << num_rows_ << "\nPhototour Directory: " << dataset_dir_ << "\n\n";
  }
}

// Reset Sampler and wakeup Master thread (functor)
Status PhototourOp::Reset() {
  MS_LOG(DEBUG) << Name() << " performing a self-reset.";
  RETURN_IF_NOT_OK(sampler_->ResetSampler());
  row_cnt_ = 0;
  return Status::OK();
}

// hand shake with Sampler, allow Sampler to call RandomAccessOp's functions to get NumRows
Status PhototourOp::InitSampler() {
  RETURN_IF_NOT_OK(sampler_->HandshakeRandomAccessOp(this));
  return Status::OK();
}

// Derived from RandomAccessOp
Status PhototourOp::GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const {
  if (cls_ids == nullptr || !cls_ids->empty() || labels_.empty()) {
    if (labels_.empty()) {
      RETURN_STATUS_UNEXPECTED("No image found in dataset, please check if Op read images successfully or not.");
    } else {
      RETURN_STATUS_UNEXPECTED(
        "Map for storaging image-index pair is nullptr or has been set in other place,"
        "it must be empty before using GetClassIds.");
    }
  }
  if(train_){
      for (size_t i = 0; i < labels_.size(); ++i) {
        (*cls_ids)[labels_[i]].push_back(i);
      }
      for (auto &pair : (*cls_ids)) {
        pair.second.shrink_to_fit();
      }
  }else{
      for (size_t i = 0; i < matches_.size(); ++i) {
        (*cls_ids)[std::get<2>(matches_[i])].push_back(i);
      }
      for (auto &pair : (*cls_ids)) {
        pair.second.shrink_to_fit();
      }
  }
  
  return Status::OK();
}

bool PhototourOp::endsWith(const std::string& s,const std::string& sub){
    return s.rfind(sub)==(s.length()-sub.length()) ? true : false;
}

// Read the meta info for each patch
// @param const std::string &data_dir - data_dir stores the info file
// @param const std::string &info_file - info file name
// @return Status The status code returned
Status PhototourOp::ReadInfoFile(const std::string &data_dir, const std::string &info_file){
    labels_.clear();
    std::string info_file_path = cv::utils::fs::join(data_dir, info_file);
    std::ifstream reader(info_file_path);
    CHECK_FAIL_RETURN_UNEXPECTED(!reader.fail(), "Invalid file, failed to open phototour info file: " + info_file_path);
    int id_3dpoint, junk;
    while (reader >> id_3dpoint >> junk){
        labels_.push_back(id_3dpoint);
    }
    reader.close();
    return Status::OK();
}

// Read the matches meta info
// @param const std::string &data_dir - data_dir stores the info file
// @param const std::string &matches_file - matches info file name
// @return Status The status code returned
Status PhototourOp::ReadMatchesFile(const std::string &data_dir, const std::string &matches_file){
    matches_.clear();
    std::string info_file_path = cv::utils::fs::join(data_dir, matches_file);
    std::ifstream reader(info_file_path);
    CHECK_FAIL_RETURN_UNEXPECTED(!reader.fail(), "Invalid file, failed to open phototour info file: " + info_file_path);
    uint32_t patch_id1, label1, unused1, patch_id2, label2, unused2, unused3;

    while (reader >> patch_id1 >> label1 >> unused1 >> patch_id2 >> label2 >> unused2 >> unused3){
        matches_.push_back(std::make_tuple(patch_id1, patch_id2, uint32_t(label1==label2)));
    }
    reader.close();
    return Status::OK();
}

// Get one piece of phototour data
// @param uint32_t index - index of data to read
// @param std::shared_ptr<Tensor> - store the indexed data
// @return Status The status code returned
Status PhototourOp::GetPhototourDataTensor(uint32_t index, std::shared_ptr<Tensor> *image_tensor){

    CHECK_FAIL_RETURN_UNEXPECTED(index < kLens.at(name_), "Index beyond limit.");


    int image_id = index / (kPatchNumPerRow * kPatchNumPerCol);
    int row_in_image = (index % (kPatchNumPerRow * kPatchNumPerCol)) / kPatchNumPerRow;
    int col_in_image = (index % (kPatchNumPerRow * kPatchNumPerCol)) % kPatchNumPerRow;


    cv::Mat image = cv::imread(image_names_[image_id], 0);

      uint32_t x = col_in_image * kColPerPatch;
      uint32_t y = row_in_image * kRowPerPatch;

      cv::Rect myROI(x, y, kColPerPatch, kRowPerPatch);
      
      // Crop the full image to that image contained by the rectangle myROI
      // Note that this doesn't copy the data
      cv::Mat croppedRef(image, myROI);
      cv::Mat cropped;
      // Copy the data into new matrix
      croppedRef.copyTo(cropped);

      uchar *uc_img = cropped.data;
      TensorShape img_tensor_shape = TensorShape({kRowPerPatch, kColPerPatch, 1});

      RETURN_IF_NOT_OK(Tensor::CreateFromMemory(img_tensor_shape, data_schema_->column(0).type(),
                                                  uc_img, image_tensor));

    return Status::OK();
}

// Read all files in the directory
// @return Status The status code returned
Status PhototourOp::WalkAllFiles(){
    std::vector<cv::String> file_names;
    cv::glob(chosen_dataset_folder_path_, file_names);
    image_names_.clear();
    for(auto&& file_name: file_names){
        if (endsWith(file_name, kImageExt)){
            image_names_.push_back(file_name);
            // image_names_.push_back(cv::utils::fs::join(chosen_dataset_folder_path_, file_name));
        }
    }
    std::sort(image_names_.begin(), image_names_.end());
    RETURN_IF_NOT_OK(ReadInfoFile(chosen_dataset_folder_path_, kInfoFile));
    RETURN_IF_NOT_OK(ReadMatchesFile(chosen_dataset_folder_path_, kMatchesFiles));
    if(train_){
      num_rows_ = labels_.size();
    }else{
      num_rows_ = matches_.size();
    }
    if (num_rows_ == 0) {
        RETURN_STATUS_UNEXPECTED(
                "Invalid data, no valid data matching the dataset API PhotoTourDataset. Please check file path or dataset API.");
    }
    // PrintDebug("walk all files end");
    return Status::OK();
}

Status PhototourOp::LaunchThreadsAndInitOp() {
  if (tree_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("Pipeline init failed, Execution tree not set.");
  }
  RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
  RETURN_IF_NOT_OK(
    tree_->LaunchWorkers(num_workers_, std::bind(&PhototourOp::WorkerEntry, this, std::placeholders::_1), "", id()));
  TaskManager::FindMe()->Post();
  RETURN_IF_NOT_OK(this->WalkAllFiles());
  
  
  RETURN_IF_NOT_OK(this->InitSampler());  // handle shake with sampler
  return Status::OK();
}

Status PhototourOp::CountTotalRows(const std::string &dir, const std::string &name, const std::string &usage, int64_t *count) {
  // the logic of counting the number of samples is copied from ParseMnistData() and uses CheckReader()
  std::shared_ptr<PhototourOp> op;
  *count = 0;
  RETURN_IF_NOT_OK(Builder().SetDir(dir).SetName(name).SetUsage(usage).Build(&op));

  RETURN_IF_NOT_OK(op->WalkAllFiles());

  if(usage == "train"){
    *count = op->labels_.size();
  }else{
    *count = op->matches_.size();
  }

  return Status::OK();
}

Status PhototourOp::ComputeColMap() {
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

Status PhototourOp::PrintDebug(std::string name) {

  std::cout << "-------into--function--" << name << "----------" << std::endl;
  std::cout << "dataset_dir_: " << dataset_dir_ << std::endl; 
  std::cout << "name_: " << name_ << std::endl; 
  std::cout << "usage_: " << usage_ << std::endl; 
  std::cout << "chosen_dataset_folder_path_: " << chosen_dataset_folder_path_ << std::endl; 
  std::cout << "train_: " << train_ << std::endl; 
  
  std::cout << "image_names_ size: " << image_names_.size() << std::endl; 
  if(image_names_.size() > 0) std::cout << "image_names_[0]: " << image_names_[0] << std::endl;

  std::cout << "matches_ size: " << matches_.size() << std::endl; 
  if(matches_.size() > 0) std::cout << "matches_[0]: " << std::get<0>(matches_[0]) << " " << std::get<1>(matches_[0]) << " "<< std::get<2>(matches_[0]) << std::endl;

  std::cout << "labels_ size: " << labels_.size() << std::endl; 
  if(labels_.size() > 0) std::cout << "labels_[0]: " << labels_[0] << std::endl;
  

  std::cout << "-------------end--------------" << std::endl;
  return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
