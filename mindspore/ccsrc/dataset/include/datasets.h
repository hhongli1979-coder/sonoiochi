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

#ifndef DATASET_API_DATASETS_H_
#define DATASET_API_DATASETS_H_

#include <vector>
#include <unordered_map>
#include <memory>
#include <set>
#include "tensor.h"

namespace mindspore {
namespace dataset {

// Forward declare
class DatasetOp;
class TensorOp;
class Sampler;
class DataPipeline;

using TensorRecord = std::unordered_map<std::string, std::shared_ptr<Tensor>>;


// Abstract class for iterating over the dataset.
class Iterator {
public:

  // Constructor
  Iterator();

  // Destructor
  ~Iterator() = default;

  // Method for building and launching the pipeline.
  // @param ops - a vector of DatasetOp in the data pipeline.
  // @return - a Status error code, returns OK if no error encountered.
  Status BuildAndLaunchTree(std::vector<std::shared_ptr<DatasetOp>> ops);

  // Function to get the next row from the data pipeline.
  // @param row - the output tensor row.
  void GetNextRow(TensorRecord *row);

  // Function to shut down the data pipeline.
  void Stop();

private:
  // Private member about the data pipeline.
  std::shared_ptr<DataPipeline> pipeline_;
};


// Abstract class to represent a dataset in the data pipeline.
class Dataset  : public std::enable_shared_from_this<Dataset> {
public:
  // Constructor
  Dataset() = default;

  // Destructor
  ~Dataset() = default;

  // Function to create a ImageFolder Dataset.
  // @notes The generated dataset has two columns ['image', 'label'].
  // @param dataset_dir - Path to the root directory that contains the dataset.
  // @param num_samples - The number of images to be included in the dataset,
  //                      default is to read all images.
  // @param num_parallel_workers - Number of workers used to read the data.
  // @param map - a class name to label map
  // @param sampler - Object used to choose samples from the dataset.
  // @return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> ImageFolderDataset(std::string dataset_dir,
                                               int64_t num_samples = 0,
                                               int32_t num_parallel_workers = 0,
                                               int32_t shuffle = -1,
                                               std::shared_ptr<Sampler> sampler = nullptr,
                                               const std::set<std::string> &extensions = {},
                                               const std::map<std::string, int32_t> & class_indexing = {},
                                               bool decode = false,
                                               int32_t num_shards = 0,
                                               int32_t shard_id = 0);

  // Function to create a Mnist Dataset.
  // @notes The generated dataset has two columns ['image', 'label'].
  // @param dataset_dir - Path to the root directory that contains the dataset.
  // @param num_samples - The number of images to be included in the dataset,
  //                      default is to read all images.
  // @param num_parallel_workers - Number of workers used to read the data.
  // @param sampler - Object used to choose samples from the dataset.
  // @return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> MnistDataset(std::string dataset_dir,
                                               int64_t num_samples = 0,
                                               int32_t num_parallel_workers = 0,
                                               std::shared_ptr<Sampler> sampler = nullptr);

  // Function to create a Album Dataset.
  // @notes The generated dataset is specified through setting a schema.
  // @param dataset_dir - Path to the root directory that contains the dataset.
  // @param data_schema - Path to dataset schema file. 
  // @param column_names - column names used to specify columns to load. 
  // @param decode - the option to decode the images in dataset
  // @param num_samples - The number of images to be included in the dataset,
  //                      default is to read all images.
  // @param num_parallel_workers - Number of workers used to read the data.
  // @param sampler - Object used to choose samples from the dataset.
  // @return Shared pointer to the current Dataset.
  static std::shared_ptr<Dataset> AlbumDataset(const std::string &dataset_dir,
		                               const std::string &data_schema,
					       const std::vector<std::string> &column_names = {},
					       bool decode = false,
                                               int64_t num_samples = 0,
                                               int32_t num_parallel_workers = 0,
                                               std::shared_ptr<Sampler> sampler = nullptr);

  // Function to create a Batch Dataset.
  // @notes Combines batch_size number of consecutive rows into batches.
  // @param batch_size - Path to the root directory that contains the dataset.
  // @param drop_remainder - Determines whether or not to drop the last possibly incomplete
  //                         batch. If True, and if there are less than batch_size rows
  //                         available to make the last batch, then those rows will
  //                         be dropped and not propagated to the next node.
  // @param num_parallel_workers - Number of workers used to read the data.
  // @return Shared pointer to the current Dataset.
  std::shared_ptr<Dataset> Batch(int32_t batch_size, bool drop_remainder = false,
                                 int32_t num_parallel_workers = 0 );

  // Function to create a Repeat Dataset.
  // @notes Repeats this dataset count times. Repeat indefinitely if count is -1.
  // @param count - Number of times the dataset should be repeated.
  // @return Shared pointer to the current Dataset.
  std::shared_ptr<Dataset> Repeat(int32_t count = -1);

  // Function to create a Map Dataset.
  // @notes Applies each operation in operations to this dataset.
  // @param operations - Vector of operations to be applied on the dataset. Operations are
  //                    applied in the order they appear in this list.
  // @param input_columns - Vector of the names of the columns that will be passed to the first
  //                        operation as input. The size of this list must match the number of
  //                        input columns expected by the first operator. The default input_columns
  //                        is the first column.
  // @param output_columns - Vector of names assigned to the columns outputted by the last operation.
  //                         This parameter is mandatory if len(input_columns) != len(output_columns).
  //                         The size of this list must match the number of output columns of the
  //                         last operation. The default output_columns will have the same
  //                         name as the input columns, i.e., the columns will be replaced.
  // @param num_parallel_workers - Number of workers used to read the data.
  // @return Shared pointer to the current Dataset.
  std::shared_ptr<Dataset> Map(std::vector<std::shared_ptr<TensorOp>> operations,
                               std::vector<std::string> input_columns = {},
                               std::vector<std::string> output_columns = {},
                               int32_t num_parallel_workers = 0);

  // Function to create an Iterator over the Dataset pipeline.
  // @return Shared pointer to the Iterator.
  std::shared_ptr<Iterator> CreateIterator();

  // Function to get the list of DatasetOp.
  // @return A vector of shared pointer to the DatasetOp.
  std::vector<std::shared_ptr<DatasetOp>> GetDatasets();

private:
  // Private member for holding the vector of datasets.
  std::vector<std::shared_ptr<DatasetOp>> datasets_;

  // Private method for Adding a DatasetOp to the pipeline.
  // @param ops - a shared pointer to DatasetOp.
  void AddNode(std::shared_ptr<DatasetOp>);
};


// Transform operations for performing computer vision.
namespace vision
{
  // Function to create a Normalize TensorOp.
  // @notes Normalize the input image with respect to mean and standard deviation.
  // @param mean - a vector of mean values for each channel, w.r.t channel order.
  // @param std - a vector of standard deviations for each channel, w.r.t. channel order.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> Normalize(std::vector<float> mean, std::vector<float> std);

  // Function to create a Decode TensorOp.
  // @notes Decode the input image in RGB mode.
  // @param rgb - a boolean of whether to decode in RGB mode or not.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> Decode(bool rgb = true);

  // Function to create a Resize TensorOp.
  // @notes Resize the input image to the given size..
  // @param size - a vector representing the output size of the resized image.
  //               If size is a single value, the image will be resized to this value with
  //               the same image aspect ratio. If size has 2 values, it should be (height, width).
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> Resize(std::vector<int32_t> size);

  // Function to create a RandomCrop TensorOp.
  // @notes Crop the input image at a random location.
  // @param size - a vector representing the output size of the cropped image.
  //               If size is a single value, a square crop of size (size, size) is returned.
  //               If size has 2 values, it should be (height, width).
  // @param padding - a vector with the value of pixels to pad the image. If 4 values are provided,
  //                  it pads the left, top, right and bottom respectively.
  // @param pad_if_needed - a boolean whether to pad the image if either side is smaller than
  //                        the given output size.
  // @param fill_value - a vector representing the pixel intensity of the borders, it is used to
  //                     fill R, G, B channels respectively.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> RandomCrop(std::vector<int32_t> size,
                                       std::vector<int32_t> padding = {0,0,0,0},
                                       bool pad_if_needed = false,
                                       std::vector<uint8_t> fill_value = {0,0,0});

  // Function to create a CenterCrop TensorOp.
  // @notes Crops the input image at the center to the given size.
  // @param size - a vector representing the output size of the cropped image.
  //               If size is a single value, a square crop of size (size, size) is returned.
  //               If size has 2 values, it should be (height, width).
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> CenterCrop(std::vector<int32_t> size);

  // Function to create a UniformAug TensorOp.
  // @notes Tensor operation to perform randomly selected augmentation.
  // @param operations - a vector of TensorOp operations.
  // @param num_ops - integer representing the number of OPs to be selected and applied.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> UniformAug(std::vector<std::shared_ptr<TensorOp>> op_list, int32_t num_ops = 2);
}

}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_API_DATASETS_H_
