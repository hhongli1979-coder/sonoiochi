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

#ifndef DATASET_INCLUDE_DATASETS_H_
#define DATASET_INCLUDE_DATASETS_H_

#include <vector>
#include <memory>
#include <set>
#include "tensor.h"
#include "iterator.h"

namespace mindspore {
namespace dataset {

// Forward declare
class DatasetOp;
class TensorOp;
class Tensor;
class TensorShape;
class Sampler;

class ImageFolderDataset;
class MnistDataset;
class BatchDataset;
class RepeatDataset;
class DataSchema;

// Abstract class to represent a dataset in the data pipeline.
class Dataset  : public std::enable_shared_from_this<Dataset> {
public:
  friend class Iterator;

  ///\brief Constructor
  Dataset();

  ///\brief Destructor
  ~Dataset() = default;

  ///\brief Pure virtual function to convert a Dataset class into a runtime dataset object.
  ///\return shared pointer to the newly created DatasetOp.
  virtual std::shared_ptr<DatasetOp> Build() = 0;

  ///\brief Pure virtual function for derived class to implement parameters validation.
  ///\return bool True if all the params are valid.
  virtual bool ValidateParams() = 0;

  ///\brief Setter function for runtime number of workers.
  ///\param[in] num_workers The number of threads in this operator.
  ///\return Shared pointer to the original object.
  std::shared_ptr<Dataset> SetNumWorkers(int32_t num_workers) {
    num_workers_ = num_workers;
    return shared_from_this();
  };

  ///\brief Function to create an Iterator over the Dataset pipeline.
  ///\return Shared pointer to the Iterator.
  std::shared_ptr<Iterator> CreateIterator();

  ///\brief Function to create an ImageFolder Dataset.
  ///\notes A source dataset that reads images from a tree of directories.
  ///        All images within one folder have the same label.
  ///        The generated dataset has two columns ['image', 'label'].
  ///\param[in] dataset_dir Path to the root directory that contains the dataset.
  ///\param[in] decode A flag to decode in ImageFolder.
  ///\param[in] sampler Object used to choose samples from the dataset. If sampler is `nullptr`,
  /// A `RandomSampler` will be used to randomly iterate the entire dataset.
  ///\param[in] extensions File extensions to be read.
  ///\param[in] class_indexing a class name to label map
  ///\return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> ImageFolder(std::string dataset_dir,
                                              bool decode = false,
                                              std::shared_ptr<Sampler> sampler = nullptr,
                                              std::set<std::string> extensions = {},
                                              std::map<std::string, int32_t> class_indexing = {});

  ///\brief Function to create a Mnist Dataset.
  ///\notes The generated dataset has two columns ['image', 'label'].
  ///\param[in] dataset_dir Path to the root directory that contains the dataset.
  ///\param[in] sampler Object used to choose samples from the dataset. If sampler is `nullptr`,
  /// A `RandomSampler` will be used to randomly iterate the entire dataset.
  ///\return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> Mnist(std::string dataset_dir,
                                        std::shared_ptr<Sampler> sampler = nullptr);

  ///\brief Function to create an Album Dataset.
  ///\notes The generated dataset is specified through setting a schema.
  ///\param[in] dataset_dir Path to the root directory that contains the dataset.
  ///\param[in] data_schema Path to dataset schema file.
  ///\param[in] column_names Column names used to specify columns to load.
  ///\param[in] decode the option to decode the images in dataset
  ///\param[in] sampler Object used to choose samples from the dataset. If sampler is `nullptr`,
  /// A `RandomSampler` will be used to randomly iterate the entire dataset.
  ///\return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> Album(const std::string &dataset_dir,
                                        const std::string &data_schema,
                                        const std::vector<std::string> &column_names = {},
                                        bool decode = false,
                                        std::shared_ptr<Sampler> sampler = nullptr);

  ///\brief Function to create a Batch Dataset.
  ///\notes Combines batch_size number of consecutive rows into batches.
  ///\param[in] batch_size Path to the root directory that contains the dataset.
  ///\param[in] drop_remainder Determines whether or not to drop the last possibly incomplete
  ///                         batch. If True, and if there are less than batch_size rows
  ///                         available to make the last batch, then those rows will
  ///                         be dropped and not propagated to the next node.
  ///\return Shared pointer to the current Dataset.
  std::shared_ptr<Dataset> Batch(int32_t batch_size, bool drop_remainder = false);

  ///\brief Function to create a Repeat Dataset.
  ///\notes Repeats this dataset count times. Repeat indefinitely if count is -1.
  ///\param[in] count Number of times the dataset should be repeated.
  ///\return Shared pointer to the current Dataset.
  std::shared_ptr<Dataset> Repeat(int32_t count = -1);

  ///\brief Function to create a Map Dataset.
  ///\notes Applies each operation in operations to this dataset.
  ///\param[in] operations Vector of operations to be applied on the dataset. Operations are
  ///                    applied in the order they appear in this list.
  ///\param[in] input_columns Vector of the names of the columns that will be passed to the first
  ///                        operation as input. The size of this list must match the number of
  ///                        input columns expected by the first operator. The default input_columns
  ///                        is the first column.
  ///\param[in] output_columns Vector of names assigned to the columns outputted by the last operation.
  ///                         This parameter is mandatory if len(input_columns) != len(output_columns).
  ///                         The size of this list must match the number of output columns of the
  ///                         last operation. The default output_columns will have the same
  ///                         name as the input columns, i.e., the columns will be replaced.
  ///\return Shared pointer to the current Dataset.
  std::shared_ptr<Dataset> Map(std::vector<std::shared_ptr<TensorOp>> operations,
                               std::vector<std::string> input_columns = {},
                               std::vector<std::string> output_columns = {});

  ///\brief Function to create a Cifar10 Dataset.
  ///\notes The generated dataset has two columns ['image', 'label'].
  ///\param[in] dataset_dir Path to the root directory that contains the dataset.
  ///\param[in] num_samples The number of images to be included in the dataset.
  ///\param[in] num_workers Number of parallel workers to read the data
  ///\param[in] shuffle Whether to perform shuffle on the dataset.
  ///\param[in] sampler Object used to choose samples from the dataset. If sampler is `nullptr`,
  /// A `RandomSampler` or a 'SequentialSample' will be used based on the shuffle parameter.
  ///\return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> Cifar10(const std::string &dataset_dir, int32_t num_samples, int32_t num_workers,
                                          bool shuffle, std::shared_ptr<Sampler> sampler);

 protected:
  std::vector<std::shared_ptr<Dataset>> children;
  std::shared_ptr<Dataset> parent;

  int32_t num_workers_;
  int32_t rows_per_buffer_;
  int32_t connector_que_size_;
};

/* ####################################### Derived Dataset classes ################################# */

class ImageFolderDataset : public Dataset {
 public:
   ImageFolderDataset(std::string dataset_dir, bool decode, std::shared_ptr<Sampler> sampler, bool recursive,
                      std::set<std::string> extensions, std::map<std::string, int32_t> class_indexing);
  ~ImageFolderDataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  std::string dataset_dir_;
  bool decode_;
  bool recursive_;
  std::shared_ptr<Sampler> sampler_;
  std::map<std::string, int32_t> class_indexing_;
  std::set<std::string> exts_;
};

class MnistDataset : public Dataset {
 public:
  MnistDataset(std::string dataset_dir, std::shared_ptr<Sampler> sampler);

  ~MnistDataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  std::string dataset_dir_;
  std::shared_ptr<Sampler> sampler_;
};

class AlbumDataset : public Dataset {
 public:
  AlbumDataset(const std::string &dataset_dir, const std::string &data_schema,
               const std::vector<std::string> &column_names, bool decode, std::shared_ptr<Sampler> sampler);

  ~AlbumDataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  std::string dataset_dir_;
  std::string schema_path_;
  std::vector<std::string> column_names_;
  bool decode_;
  std::shared_ptr<Sampler> sampler_;
};

class BatchDataset : public Dataset {
 public:
  BatchDataset(int32_t batch_size, bool drop_remainder, bool pad, std::vector<std::string> cols_to_map,
               std::map<std::string, std::pair<TensorShape, std::shared_ptr<Tensor>>> pad_map);

  ~BatchDataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  int32_t batch_size_;
  bool drop_remainder_;
  bool pad_;
  std::vector<std::string> cols_to_map_;
  std::map<std::string, std::pair<TensorShape, std::shared_ptr<Tensor>>> pad_map_;

};

class RepeatDataset : public Dataset {
 public:
  RepeatDataset(uint32_t count);

  ~RepeatDataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  uint32_t repeat_count_;

};

class MapDataset : public Dataset {
 public:
  MapDataset(std::vector<std::shared_ptr<TensorOp>> operations, std::vector<std::string> input_columns = {},
             std::vector<std::string> output_columns = {});

  ~MapDataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  std::vector<std::shared_ptr<TensorOp>> operations_;
  std::vector<std::string> input_columns_;
  std::vector<std::string> output_columns_;
};

class Cifar10Dataset : public Dataset {
 public:
  Cifar10Dataset(const std::string &dataset_dir, int32_t num_samples, int32_t num_workers, bool shuffle,
                 std::shared_ptr<Sampler> sampler);

  ~Cifar10Dataset() = default;

  std::shared_ptr<DatasetOp> Build() override;

  bool ValidateParams() override;

 private:
  std::string dataset_dir_;
  int32_t num_samples_;
  int32_t num_workers_;
  bool shuffle_;
  std::shared_ptr<Sampler> sampler_;
};

}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_INCLUDE_DATASETS_H_
