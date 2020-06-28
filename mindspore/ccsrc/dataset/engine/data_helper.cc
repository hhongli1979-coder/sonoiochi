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
#include "dataset/engine/data_helper.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <nlohmann/json.hpp>

#include "common/utils.h"
#include "dataset/util/status.h"
#include "dataset/core/tensor_shape.h"
#include "utils/log_adapter.h"
#include "dataset/util/de_error.h"

namespace mindspore {
namespace dataset {
namespace api {
// Constructor 1: Simple constructor that just saves a file name
DataHelper::DataHelper(const std::string &file_name) : file_name_(file_name) {}

// Destructor
DataHelper::~DataHelper() = default;

// A print method typically used for debugging
void DataHelper::Print(std::ostream &out) const { out << "  Name          : " << file_name_ << "\n"; }

Status DataHelper::UpdateArrayValue(const std::string &key, const std::vector<int32_t> &value,
                                    const std::string &out_file) {
  try {
    std::ifstream in(file_name_);
    MS_LOG(INFO) << "Filename: " << file_name_ << ".";
    nlohmann::json js;
    in >> js;
    in.close();
    js[key] = value;
    MS_LOG(INFO) << "Write outfile is: " << js << ".";
    std::ofstream o(file_name_, std::ofstream::trunc);
    o << js;
    o.close();
  }
  // Catch any exception and convert to Status return code
  catch (const std::exception &err) {
    RETURN_STATUS_UNEXPECTED("Update json failed ");
  }
  return Status::OK();
}

Status DataHelper::UpdateStringValue(const std::string &key, const std::string &value, const std::string &out_file) {
  return Status::OK();
}

Status DataHelper::WriteImage(const std::string &key, const std::vector<int32_t> &value) { return Status::OK(); }
}  // namespace api
}  // namespace dataset
}  // namespace mindspore
