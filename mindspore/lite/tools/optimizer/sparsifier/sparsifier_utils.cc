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

#include <climits>
#include <common/log_adapter.h>
#include <fstream>
#include <common/utils.h>
#include "sparsifier_utils.h"
namespace mindspore {
namespace opt {
STATUS ParseConfigFile(std::string config_file_path, PostSparsifyConfig &post_sparsify_config) {
  if (config_file_path.empty() || config_file_path.length() >= PATH_MAX) {
    MS_LOG(ERROR) << "invalid config path!";
    return RET_PARAM_INVALID;
  }
  // check whether config file path is valid
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "New an object failed.";
    return RET_ERROR;
  }
#ifdef _WIN32
  if (_fullpath(resolved_path.get(), config_file_path.c_str(), kMaxNum1024) != nullptr) {
    config_file_path = string(resolved_path.get());
  }
#else
  if (realpath(config_file_path.c_str(), resolved_path.get()) != nullptr) {
    config_file_path = std::string(resolved_path.get());
  }
#endif
  std::ifstream fs(config_file_path.c_str(), std::ifstream::in);
  if (!fs.is_open()) {
    MS_LOG(ERROR) << "config file open failed: " << config_file_path;
    return RET_PARAM_INVALID;
  }

//  std::string INPUT_SHAPES = "input_shapes";
  std::string IMAGE_PATH = "image_path";
  std::string EPOCH_NUM = "epoch_num";
  std::string BATCH_COUNT = "batch_count";
//  std::string THREAD_NUM = "thread_num";
//  std::string METHOD_X = "method_x";
//  std::string MIXED = "mixed";
//  std::string MEAN_ERROR_THRESHOLD = "mean_error_threshold";
//  std::string BIAS_CORRECTION = "bias_correction";

  std::map<std::string, std::function<void(PostSparsifyConfig &, std::string)>> value_parser;
//  value_parser[INPUT_SHAPES] = ParseInputShape;
  value_parser[IMAGE_PATH] = ParseImagePath;
  value_parser[EPOCH_NUM] = ParseEpochNum;
  value_parser[BATCH_COUNT] = ParseBatchCount;
//  value_parser[THREAD_NUM] = ParseThreadNum;

  std::string line;
  while (std::getline(fs, line)) {
    lite::Trim(&line);
    if (line.empty()) {
      continue;
    }
    auto index = line.find('=');
    if (index == std::string::npos) {
      MS_LOG(ERROR) << "the config file is invalid, can not find '=', please check";
      return RET_PARAM_INVALID;
    }
    auto key = line.substr(0, index);
    auto value = line.substr(index + 1);
    lite::Trim(&key);
    lite::Trim(&value);
    auto it = value_parser.find(key);
    if (it != value_parser.end()) {
      it->second(post_sparsify_config, value);
    } else {
      MS_LOG(WARNING) << "unsupported parameter: " << key;
    }
  }

  for (const auto &path: post_sparsify_config.image_paths_) {
    MS_LOG(DEBUG) << "calibration data_path: " << path;
  }
  MS_LOG(DEBUG) << "batch_count: " << post_sparsify_config.batch_count_;
  fs.close();
  return RET_OK;
}

void ParseEpochNum(PostSparsifyConfig &post_sparsify_config, std::string value) {
  post_sparsify_config.epoch_num_ = std::stoul(value);
}
void ParseBatchCount(PostSparsifyConfig &post_sparsify_config, std::string value) {
  post_sparsify_config.batch_count_ = std::stoul(value);
}
void ParseImagePath(PostSparsifyConfig &post_sparsify_config, std::string raw_image_paths) {
  // name:path,name:path
  auto ind = raw_image_paths.find(',');
  while (ind != std::string::npos) {
    auto one_image_path = raw_image_paths.substr(0, ind);
    auto split = one_image_path.find(':');
    if (split != std::string::npos) {
      auto one_name = one_image_path.substr(0, split);
      lite::Trim(&one_name);
      auto one_path = one_image_path.substr(split, one_image_path.size());
      lite::Trim(&one_path);
      post_sparsify_config.image_paths_[one_name] = one_path;
    } else {
      MS_LOG(ERROR) << "invalid config file for image_path";
    }
    raw_image_paths = raw_image_paths.substr(ind + 1);
    lite::Trim(&raw_image_paths);
    ind = raw_image_paths.find(',');
  }
  auto split = raw_image_paths.find(':');
  if (split != std::string::npos) {
    auto one_name = raw_image_paths.substr(0, split);
    lite::Trim(&one_name);
    auto one_path = raw_image_paths.substr(split, raw_image_paths.size());
    lite::Trim(&one_path);
    post_sparsify_config.image_paths_[one_name] = one_path;
  } else {
    MS_LOG(ERROR) << "invalid config file for image_path";
  }
}
}  // namespace opt
}  // namespace mindspore