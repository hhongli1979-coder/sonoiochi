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

#include "tools/converter/config_parser/config_file_parser.h"
#include "tools/common/parse_config_utils.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"

namespace mindspore {
namespace lite {
int ConfigFileParser::ParseConfigFile(const std::string &config_file_path) {
  std::map<std::string, std::map<std::string, std::string>> maps;
  auto ret = mindspore::lite::ParseConfigFile(config_file_path, &maps);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "image_path=input1:/mnt/calibration_input1_path";
    return ret;
  }
  ParseDataPreProcessString(maps);
  ParseCommonQuantString(maps);
  ParseMixedBitQuantString(maps);
  ParseFullQuantString(maps);
  return RET_OK;
}

std::string ConfigFileParser::FindMapValue(const std::map<std::string, std::string> &map, const std::string &key) {
  if (map.find(key) == map.end()) {
    return "";
  } else {
    return map.at(key);
  }
}

void ConfigFileParser::ParseDataPreProcessString(
  const std::map<std::string, std::map<std::string, std::string>> &maps) {
  if (maps.find(DATA_PREPROCESS_PARAM) != maps.end()) {
    const auto &map = maps.at(DATA_PREPROCESS_PARAM);
    data_pre_process_string_.calibrate_path = FindMapValue(map, "calibrate_path");
    data_pre_process_string_.calibrate_size = FindMapValue(map, "calibrate_size");
    data_pre_process_string_.input_type = FindMapValue(map, "input_type");
    data_pre_process_string_.image_to_format = FindMapValue(map, "image_to_format");
    data_pre_process_string_.normalize_mean = FindMapValue(map, "normalize_mean");
    data_pre_process_string_.normalize_std = FindMapValue(map, "normalize_std");
    data_pre_process_string_.resize_width = FindMapValue(map, "resize_width");
    data_pre_process_string_.resize_height = FindMapValue(map, "resize_height");
    data_pre_process_string_.resize_method = FindMapValue(map, "resize_method");
    data_pre_process_string_.center_crop_width = FindMapValue(map, "center_crop_width");
    data_pre_process_string_.center_crop_height = FindMapValue(map, "center_crop_height");
  }
}

void ConfigFileParser::ParseCommonQuantString(const std::map<std::string, std::map<std::string, std::string>> &maps) {
  if (maps.find(COMMON_QUANT_PARAM) != maps.end()) {
    const auto &map = maps.at(COMMON_QUANT_PARAM);
    common_quant_string_.quant_type = FindMapValue(map, "quant_type");
    common_quant_string_.bit_num = FindMapValue(map, "bit_num");
    common_quant_string_.min_quant_weight_size = FindMapValue(map, "min_quant_weight_size");
    common_quant_string_.min_quant_weight_channel = FindMapValue(map, "min_quant_weight_channel");
  }
}

void ConfigFileParser::ParseMixedBitQuantString(const std::map<std::string, std::map<std::string, std::string>> &maps) {
  if (maps.find(MIXED_BIT_WEIGHT_QUANT_PARAM) != maps.end()) {
    const auto &map = maps.at(MIXED_BIT_WEIGHT_QUANT_PARAM);
    mixed_bit_quant_string_.init_scale = FindMapValue(map, "init_scale");
  }
}

void ConfigFileParser::ParseFullQuantString(const std::map<std::string, std::map<std::string, std::string>> &maps) {
  if (maps.find(FULL_QUANT_PARAM) != maps.end()) {
    const auto &map = maps.at(FULL_QUANT_PARAM);
    full_quant_string_.activation_quant_method = FindMapValue(map, "activation_quant_method");
    full_quant_string_.bias_correction = FindMapValue(map, "bias_correction");
  }
}
}  // namespace lite
}  // namespace mindspore
