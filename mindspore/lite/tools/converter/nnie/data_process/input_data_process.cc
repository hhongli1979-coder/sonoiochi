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
#include "data_process/input_data_process.h"
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
#include "opencv2/opencv.hpp"
#include "google/protobuf/io/coded_stream.h"

namespace mindspore {
namespace dataprocess {
namespace {
constexpr size_t kMaxLineCount = 9999;
constexpr size_t kChannelNumOne = 1;
constexpr size_t kChannelNumThree = 3;
constexpr int RET_ERROR = -1;
constexpr int RET_OK = 0;
}  // namespace

std::string GetAbsolutePathFromReferPath(const std::string &relative_path, const std::string &refer) {
  if (relative_path[0] == '/') {
    return relative_path;
  } else {
    return refer + "/" + relative_path;
  }
}

int ChannelMeanParser(std::vector<float> *channel_mean, char *mean_real_path, int norm_type,
                      const CaffeInputParameter &blob) {
  if (norm_type == MEAN_FILE || norm_type == MEAN_FILE_WITH_DATA_SCALE) {
    cv::Mat m_mat(blob.mean_w, blob.mean_h, CV_32FC(blob.mean_c), reinterpret_cast<void *>(blob.data_ptr));
    cv::Scalar mean_sc = cv::mean(m_mat);
    for (int i = 0; i < blob.mean_c; i++) {
      channel_mean->push_back(mean_sc[i]);
    }
  } else if (norm_type == CHANNEL_MEAN_VALUE || norm_type == CHANNEL_MEAN_VALUE_WITH_DATA_SCALE) {
    std::ifstream ifs(mean_real_path);
    if (!(ifs.good() && ifs.is_open())) {
      std::cerr << "file: " << mean_real_path << " open failed";
      return RET_ERROR;
    }

    size_t line_count = 0;
    std::string line;
    while (!ifs.eof()) {
      if (line_count++ > kMaxLineCount) {
        std::cerr << "the line count is exceeds the maximum range 9999.";
        return RET_ERROR;
      }
      getline(ifs, line);
      if (line.size() > 0) {
        channel_mean->push_back(strtod(line.c_str(), nullptr));
        if (channel_mean->size() > kChannelNumThree) {
          std::cerr << "mean channel is larger than 3.";
          return RET_ERROR;
        }
      }
    }
  }

  return RET_OK;
}

int GetImageFiles(std::vector<std::string> *image_files, const std::string &image_list) {
  std::ifstream ifs(image_list);

  if (!(ifs.good() && ifs.is_open())) {
    std::cerr << "file: " << image_list << " open failed";
    return RET_ERROR;
  }

  size_t line_count = 0;
  std::string file_path;
  while (!ifs.eof()) {
    if (line_count++ > kMaxLineCount) {
      std::cerr << "the line count is exceeds the maximum range 9999.";
      return RET_ERROR;
    }
    getline(ifs, file_path);
    if (!file_path.empty()) {
      image_files->push_back(file_path);
    }
  }
  if (image_files->empty()) {
    std::cerr << "image_list file is null.";
    return RET_ERROR;
  }

  return RET_OK;
}

int ReadImagePreprocess(std::vector<std::vector<std::vector<float>>> *batch_inputs,
                        const std::vector<std::string> &image_files, const std::string &wk_directory,
                        const std::vector<int> &input_shape, float data_scale, const std::vector<float> &channel_mean,
                        bool bgr_to_rgb, int norm_type) {
  char image_real_path[PATH_MAX] = {0};
  std::vector<std::vector<float>> batch_input;
  for (const auto &image_file : image_files) {
    std::string image_path = GetAbsolutePathFromReferPath(image_file, wk_directory);
#ifdef _WIN32
    char *real_path = _fullpath(image_real_path, image_path.c_str(), 1024);
#else
    char *real_path = realpath(image_path.c_str(), image_real_path);
#endif
    if (real_path == nullptr) {
      std::cerr << "Get image file failed, file is" << image_path;
      return RET_ERROR;
    }
    cv::Mat image;
    if (input_shape[1] == kChannelNumThree) {
      image = cv::imread(image_real_path, cv::IMREAD_COLOR);
      if (bgr_to_rgb) {
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
      }
    } else if (input_shape[1] == kChannelNumOne) {
      image = cv::imread(image_real_path, cv::IMREAD_GRAYSCALE);
    } else {
      std::cerr << "unsupported mean channel num:" << channel_mean.size();
      return RET_ERROR;
    }

    cv::Mat temp;
    cv::resize(image, temp, cv::Size(input_shape[3], input_shape[2]));
    cv::Mat floatMat;
    std::vector<float> mean_val(input_shape[1], 0);
    if (mean_val.size() != channel_mean.size()) {
      std::cerr << "The size of mean_val is not equal to size of channel_mean.";
      return RET_ERROR;
    }
    if ((norm_type == MEAN_FILE_WITH_DATA_SCALE) || (norm_type == CHANNEL_MEAN_VALUE_WITH_DATA_SCALE)) {
      mean_val = channel_mean;
    } else if ((norm_type == MEAN_FILE) || (norm_type == CHANNEL_MEAN_VALUE)) {
      data_scale = 1;
      mean_val = channel_mean;
    } else if (norm_type == NO_PREPRO) {
      data_scale = 1;
    }

    if (mean_val.size() == 3) {
      temp.convertTo(floatMat, CV_32FC(mean_val.size()), data_scale);
      cv::Mat imgMean(floatMat.size(), CV_32FC3,
                      cv::Scalar(data_scale * mean_val[0], data_scale * mean_val[1], data_scale * mean_val[2]));
      floatMat = floatMat - imgMean;
    } else {
      temp.convertTo(floatMat, CV_32FC(mean_val.size()), data_scale, -data_scale * mean_val[0]);
    }

    batch_input.push_back(std::vector<float>());
    batch_input[batch_input.size() - 1].resize(floatMat.total() * floatMat.channels());
    auto dst = batch_input[batch_input.size() - 1].data();
    int nl = floatMat.rows;
    int nc = floatMat.cols * floatMat.channels();

    for (int j = 0; j < nl; j++) {
      float *data = floatMat.ptr<float>(j);
      memcpy(dst, data, nc * sizeof(float));
      dst += nc;
    }
  }
  if (batch_input.size() == 0) {
    std::cerr << "no image file.";
    return RET_ERROR;
  }
  batch_inputs->push_back(batch_input);

  return RET_OK;
}

extern "C" bool ImageInputsDataGenerate(std::vector<std::vector<std::vector<float>>> *batch_inputs,
                                        char *mean_real_path, int norm_type, const CaffeInputParameter &blob,
                                        int input_channel, char *image_list, char *rgb_order, char *wk_directory,
                                        const std::vector<int> &input_shape, float data_scale) {
  std::vector<float> channel_mean;
  if (ChannelMeanParser(&channel_mean, mean_real_path, norm_type, blob) != RET_OK) {
    std::cerr << "Parser channel mean failed";
    return false;
  }
  if ((!channel_mean.empty()) && (input_channel != static_cast<int>(channel_mean.size()))) {
    std::cerr << "mean channel must be equal to input channel:" << channel_mean.size() << "!=" << input_channel
              << std::endl;
    return false;
  }
  bool bgr_to_rgb = false;
  if (std::string(rgb_order) == "RGB") {
    bgr_to_rgb = true;
    if (channel_mean.size() == kChannelNumThree) {
      auto temp_m = channel_mean[0];
      channel_mean[0] = channel_mean[2];
      channel_mean[2] = temp_m;
    }
  }

  std::vector<std::string> image_files;
  if (GetImageFiles(&image_files, std::string(image_list)) != RET_OK) {
    std::cerr << "Get image path failed";
    return false;
  }

  if (ReadImagePreprocess(batch_inputs, image_files, std::string(wk_directory), input_shape, data_scale, channel_mean,
                          bgr_to_rgb, norm_type) != RET_OK) {
    std::cerr << "Read image and preprocess failed";
    return false;
  }

  return true;
}
}  // namespace dataprocess
}  // namespace mindspore
