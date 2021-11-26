/**
* Copyright 2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/engine/datasetops/source/kinetics700_op.h"

#include <fstream>
#include <iomanip>
#include <set>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/engine/datasetops/source/sampler/sequential_sampler.h"
#include "minddata/dataset/engine/datasetops/source/video_clips.h"
#include "minddata/dataset/engine/db_connector.h"
#include "minddata/dataset/engine/execution_tree.h"
#include "utils/ms_utils.h"
#include "utils/file_utils.h"

namespace mindspore {
namespace dataset {

Kinetics700Op::Kinetics700Op(std::string usage, int32_t num_workers, std::string folder_path, int32_t queue_size,
                            std::unique_ptr<DataSchema> data_schema, std::shared_ptr<SamplerRT> sampler)
   : MappableLeafOp(num_workers, queue_size, std::move(sampler)),
     folder_path_(std::move(folder_path)),
     usage_(std::move(usage)),
     data_schema_(std::move(data_schema)),
     image_path_({}),
     label_path_({}) {
 io_block_queues_.Init(num_workers, queue_size);
}

// Load 1 TensorRow (image,label) using 1 MnistLabelPair.
Status Kinetics700Op::LoadTensorRow(row_id_type row_id, TensorRow *trow) {
 MnistLabelPair mnist_pair = image_label_pairs_[row_id];
 std::shared_ptr<Tensor> image, label;
 // make a copy of cached tensor
 RETURN_IF_NOT_OK(Tensor::CreateFromTensor(mnist_pair.first, &image));
 RETURN_IF_NOT_OK(Tensor::CreateScalar(mnist_pair.second, &label));

 (*trow) = TensorRow(row_id, {std::move(image), std::move(label)});
 trow->setPath({image_path_[row_id], label_path_[row_id]});
 return Status::OK();
}

void Kinetics700Op::Print(std::ostream &out, bool show_all) const {
 if (!show_all) {
   // Call the super class for displaying any common 1-liner info
   ParallelOp::Print(out, show_all);
   // Then show any custom derived-internal 1-liner info for this op
   out << "\n";
 } else {
   // Call the super class for displaying any common detailed info
   ParallelOp::Print(out, show_all);
   // Then show any custom derived-internal stuff
   out << "\nNumber of rows:" << num_rows_ << "\n" << " Directory: " << folder_path_ << "\n\n";
 }
}

// Derived from RandomAccessOp
Status Kinetics700Op::GetClassIds(std::map<int32_t, std::vector<int64_t>> *cls_ids) const {
 if (cls_ids == nullptr || !cls_ids->empty() || image_label_pairs_.empty()) {
   if (image_label_pairs_.empty()) {
     RETURN_STATUS_UNEXPECTED("Invalid data, no image found in " + DatasetName() + " file.");
   } else {
     RETURN_STATUS_UNEXPECTED(
       "[Internal ERROR] Map for containing image-index pair is nullptr or has been set in other place,"
       "it must be empty before using GetClassIds.");
   }
 }
 for (size_t i = 0; i < image_label_pairs_.size(); ++i) {
   (*cls_ids)[image_label_pairs_[i].second].push_back(i);
 }
 for (auto &pair : (*cls_ids)) {
   pair.second.shrink_to_fit();
 }
 return Status::OK();
}

Status Kinetics700Op::LaunchThreadsAndInitOp() {
 if (tree_ == nullptr) {
   RETURN_STATUS_UNEXPECTED("[Internal ERROR] Pipeline init failed, Execution tree not set.");
 }
 RETURN_IF_NOT_OK(io_block_queues_.Register(tree_->AllTasks()));
 RETURN_IF_NOT_OK(wait_for_workers_post_.Register(tree_->AllTasks()));
 RETURN_IF_NOT_OK(
   tree_->LaunchWorkers(num_workers_, std::bind(&MnistOp::WorkerEntry, this, std::placeholders::_1), "", id()));
 TaskManager::FindMe()->Post();
 RETURN_IF_NOT_OK(this->WalkAllFiles());
 RETURN_IF_NOT_OK(this->ParseMnistData());
 RETURN_IF_NOT_OK(this->InitSampler());  // handle shake with sampler
 return Status::OK();
}

Status Kinetics700Op::CountTotalRows(const std::string &dir, const std::string &usage, int64_t *count) {
 // the logic of counting the number of samples is copied from ParseMnistData() and uses CheckReader()
 *count = 0;
 const int64_t num_samples = 0;
 const int64_t start_index = 0;
 auto sampler = std::make_shared<SequentialSamplerRT>(start_index, num_samples);
 auto schema = std::make_unique<DataSchema>();
 RETURN_IF_NOT_OK(schema->AddColumn(ColDescriptor("image", DataType(DataType::DE_UINT8), TensorImpl::kCv, 1)));
 TensorShape scalar = TensorShape::CreateScalar();
 RETURN_IF_NOT_OK(
   schema->AddColumn(ColDescriptor("label", DataType(DataType::DE_UINT32), TensorImpl::kFlexible, 0, &scalar)));
 std::shared_ptr<ConfigManager> cfg = GlobalContext::config_manager();
 int32_t num_workers = cfg->num_parallel_workers();
 int32_t op_connect_size = cfg->op_connector_size();
 auto op = std::make_shared<MnistOp>(usage, num_workers, dir, op_connect_size, std::move(schema), std::move(sampler));
 RETURN_IF_NOT_OK(op->WalkAllFiles());

 for (size_t i = 0; i < op->image_names_.size(); ++i) {
   std::ifstream image_reader;
   image_reader.open(op->image_names_[i], std::ios::binary);
   std::ifstream label_reader;
   label_reader.open(op->label_names_[i], std::ios::binary);

   uint32_t num_images;
   RETURN_IF_NOT_OK(op->CheckImage(op->image_names_[i], &image_reader, &num_images));
   uint32_t num_labels;
   RETURN_IF_NOT_OK(op->CheckLabel(op->label_names_[i], &label_reader, &num_labels));
   CHECK_FAIL_RETURN_UNEXPECTED((num_images == num_labels),
                                "Invalid data, num of images is not equal to num of labels.");
   *count = *count + num_images;

   // Close the readers
   image_reader.close();
   label_reader.close();
 }

 return Status::OK();
}

Status Kinetics700Op::ComputeColMap() {
 // set the column name map (base class field)
 if (column_name_id_map_.empty()) {
   for (int32_t i = 0; i < data_schema_->NumColumns(); ++i) {
     column_name_id_map_[data_schema_->Column(i).Name()] = i;
   }
 } else {
   MS_LOG(WARNING) << "Column name map is already set!";
 }
 return Status::OK();
}

}  // namespace dataset
}  // namespace mindspore
