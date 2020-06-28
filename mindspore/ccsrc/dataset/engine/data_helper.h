/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef DATASET_ENGINE_DATA_HELPER_H_
#define DATASET_ENGINE_DATA_HELPER_H_

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>
#include "dataset/core/constants.h"
#include "dataset/core/data_type.h"
#include "dataset/core/tensor_shape.h"
#include "dataset/util/status.h"

namespace mindspore {
namespace dataset {
namespace api {

// simple class to to do data manipulation, contains helper function to update files in dataset
class DataHelper {
 public:
  // Constructor
  // The takes in a file location
  // @param schema_file_path - Filename to write to
  DataHelper(const std::string &file_name);

  // Destructor
  ~DataHelper();

  // Update a json file field with a vector of integers
  // @param key - Key of field to write to
  // @param value - value array to be writte to file
  // @param out_file - optional input for output file path
  // @return Status - The error code return
  Status UpdateArrayValue(const std::string &key, const std::vector<int32_t> &value, const std::string &out_file = "");

  // Update a json file field with a string - To be implemented
  // @param key - Key of field to write to
  // @param value - value array to be writte to file
  // @param out_file - optional input for output file path
  // @return Status - The error code return
  Status UpdateStringValue(const std::string &key, const std::string &value, const std::string &out_file = "");

  // Write a file with an image tensor - To be implemented
  // @param out_file - Image file to write to
  // @param value - Image Tensor to be writte to file
  // @return Status - The error code return
  Status WriteImage(const std::string &out_file, const std::vector<int32_t> &value);

  // A print method typically used for debugging
  // @param out - The output stream to write output to
  void Print(std::ostream &out) const;

  // << Stream output operator overload
  // @notes This allows you to write the debug print info using stream operators
  // @param out - reference to the output stream being overloaded
  // @param ds - reference to the DataSchema to display
  // @return - the output stream must be returned
  friend std::ostream &operator<<(std::ostream &out, const DataHelper &dh) {
    dh.Print(out);
    return out;
  }

 private:
  std::string file_name_;
};
}  // namespace api
}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_ENGINE_DATA_HELPER_H_
