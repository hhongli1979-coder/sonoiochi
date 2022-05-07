/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef BENCHMARK_H_
#define BENCHMARK_H_

#include <getopt.h>
#include <csignal>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <memory>
#include <cfloat>
#include <random>
#include <utility>
#include <unordered_map>

#include "mindspore-lite/include/api/model.h"
#include "mindspore-lite/include/api/context.h"
#include "mindspore-lite/include/api/status.h"
#include "mindspore-lite/include/api/types.h"
#include "mindspore-lite/include/api/data_type.h"

constexpr float kNumRelativeTolerance = 1e-5;
constexpr float kNumAbsoluteTolerance = 1e-8;
constexpr float kNumMinAbsoluteError = 1e-5;
constexpr float kNumDefaultLoopCount = 10;
constexpr float kNumDefaultNumThread = 2;
constexpr float kNumDefaultWarmUpLoopCount = 3;
constexpr float kNumDefaultAccuracyThreshold = 0.5;
constexpr float kNumDefaultPrintLen = 50;
constexpr float kNumPercentage = 100;
constexpr float kNumMinMeanError = 0.0000001;

enum InDataType { kImage = 0, kBinary = 1 };
namespace mindspore::lite {
#ifdef ENABLE_ARM64
struct PerfResult {
  int64_t nr;
  struct {
    int64_t value;
    int64_t id;
  } values[2];
};
struct PerfCount {
  int64_t value[2];
};
#endif

struct CheckTensor {
  CheckTensor(const std::vector<size_t> &shape, const std::vector<float> &data,
              const std::vector<std::string> &strings_data = {""}) {
    this->shape = shape;
    this->data = data;
    this->strings_data = strings_data;
  }
  std::vector<size_t> shape;
  std::vector<float> data;
  std::vector<std::string> strings_data;
};

struct Flag {
  std::string model_file_;
  std::string in_data_file_;
  std::vector<std::string> input_data_list_;
  InDataType in_data_type_ = kBinary;
  std::string in_data_type_in_ = "bin";
  int cpu_bind_mode_ = 0;  // 0: NO_BIND, 1: HIGHER_CPU, 2: MID_CPU
  // MarkPerformance
  int loop_count_ = kNumDefaultLoopCount;
  int num_threads_ = kNumDefaultNumThread;
  bool enable_fp16_ = false;
  int warm_up_loop_count_ = kNumDefaultWarmUpLoopCount;
  // MarkAccuracy
  std::string benchmark_data_file_;
  std::string benchmark_data_type_ = "FLOAT";
  float accuracy_threshold_ = kNumDefaultAccuracyThreshold;
  // Resize
  std::string resize_dims_in_;
  std::vector<std::vector<int64_t>> resize_dims_;

  std::string device_ = "CPU";
  bool time_profiling_ = false;
  bool perf_profiling_ = false;
  std::string perf_event_ = "CYCLE";
  bool dump_profiling_ = false;
};

class Benchmark {
 public:
  explicit Benchmark(Flag *flag) : flags_(flag) {}

  virtual ~Benchmark();

  mindspore::Status Init();
  mindspore::Status RunBenchmark();

 private:
  // call GenerateInputData or ReadInputFile to init inputTensors
  mindspore::Status LoadInput();

  // call GenerateRandomData to fill inputTensors
  mindspore::Status GenerateInputData();

  mindspore::Status GenerateRandomData(size_t size, void *data, DataType data_type);

  mindspore::Status ReadInputFile();

  mindspore::Status ReadCalibData();

  mindspore::Status ReadTensorData(std::ifstream &in_file_stream, const std::string &tensor_name,
                                   const std::vector<size_t> &dims);

  mindspore::Status CompareOutput();

  mindspore::MSTensor *GetTensorByNameOrShape(const std::string &node_or_tensor_name, const std::vector<size_t> &dims);

  mindspore::MSTensor *GetTensorByNodeShape(const std::vector<size_t> &node_shape);

  mindspore::Status CompareStringData(const std::string &name, const std::vector<std::string> &calib_strings,
                                      const std::vector<std::string> &output_strings);

  mindspore::Status CompareDataGetTotalBiasAndSize(const std::string &name, mindspore::MSTensor *tensor,
                                                   float *total_bias, int *total_size);

  mindspore::Status InitCallbackParameter();

  mindspore::Status InitTimeProfilingCallbackParameter();

  mindspore::Status InitPerfProfilingCallbackParameter();

  mindspore::Status InitDumpProfilingCallbackParameter();

  mindspore::Status PrintResult(const std::vector<std::string> &title,
                                const std::map<std::string, std::pair<int, float>> &result);

  void InitContext(const std::shared_ptr<mindspore::Context> &context);

#ifdef ENABLE_ARM64
  mindspore::Status PrintPerfResult(const std::vector<std::string> &title,
                                    const std::map<std::string, std::pair<int, struct PerfCount>> &result);
#endif

  mindspore::Status PrintInputData();

  // tensorData need to be converter first
  template <typename T>
  float CompareData(const std::string &nodeName, const std::vector<int64_t> &msShape, const void *tensor_data) {
    const T *msTensorData = static_cast<const T *>(tensor_data);
    auto iter = this->benchmark_data_.find(nodeName);
    if (iter != this->benchmark_data_.end()) {
      std::vector<size_t> castedMSShape;
      size_t shapeSize = 1;
      for (int64_t dim : msShape) {
        castedMSShape.push_back(size_t(dim));
        shapeSize *= dim;
      }

      CheckTensor *calibTensor = iter->second;
      if (calibTensor->shape != castedMSShape) {
        std::cout << "Shape of mslite output(";
        for (auto dim : castedMSShape) {
          std::cout << dim << ",";
        }
        std::cout << ") and shape source model output(";
        for (auto dim : calibTensor->shape) {
          std::cout << dim << ",";
        }
        std::cout << ") are different";
        return -1;
      }
      size_t errorCount = 0;
      float meanError = 0;
      std::cout << "Data of node " << nodeName << " : ";
      for (size_t j = 0; j < shapeSize; j++) {
        if (j < kNumDefaultPrintLen) {
          std::cout << static_cast<float>(msTensorData[j]) << " ";
        }

        if (std::is_same<T, float>::value && (std::isnan(msTensorData[j]) || std::isinf(msTensorData[j]))) {
          std::cerr << "Output tensor has nan or inf data, compare fail" << std::endl;
          return -1;
        }

        auto tolerance = kNumAbsoluteTolerance + kNumRelativeTolerance * fabs(calibTensor->data.at(j));
        auto absoluteError = std::fabs(msTensorData[j] - calibTensor->data.at(j));
        if (absoluteError > tolerance) {
          if (fabs(calibTensor->data.at(j) - 0.0f) < FLT_EPSILON) {
            if (absoluteError > kNumMinAbsoluteError) {
              meanError += absoluteError;
              errorCount++;
            } else {
              continue;
            }
          } else {
            // just assume that atol = rtol
            meanError += absoluteError / (fabs(calibTensor->data.at(j)) + FLT_MIN);
            errorCount++;
          }
        }
      }
      std::cout << std::endl;
      if (meanError > 0.0f) {
        meanError /= errorCount;
      }

      if (meanError <= kNumMinMeanError) {
        std::cout << "Mean bias of node/tensor " << nodeName << " : 0%" << std::endl;
      } else {
        std::cout << "Mean bias of node/tensor " << nodeName << " : " << meanError * kNumPercentage << "%" << std::endl;
      }
      return meanError;
    } else {
      std::cout << "%s is not in Source Model output" << nodeName.c_str();
      return -1;
    }
  }

  template <typename T, typename Distribution>
  void FillInputData(size_t size, void *data, Distribution distribution) {
    if (data == nullptr) {
      std::cout << "data is nullptr.";
      return;
    }
    auto elements_num = size / sizeof(T);
    (void)std::generate_n(static_cast<T *>(data), elements_num,
                          [&]() { return static_cast<T>(distribution(random_engine_)); });
  }

  mindspore::Status MarkPerformance();

  mindspore::Status MarkAccuracy();

 private:
  struct Flag *flags_;
  mindspore::Model model_;
  std::vector<mindspore::MSTensor> ms_inputs_;
  std::vector<std::string> benchmark_tensor_names_;
  std::unordered_map<std::string, CheckTensor *> benchmark_data_;
  std::unordered_map<std::string, DataType> data_type_map_{{"FLOAT", DataType::kNumberTypeFloat32},
                                                           {"INT8", DataType::kNumberTypeInt8},
                                                           {"INT32", DataType::kNumberTypeInt32},
                                                           {"UINT8", DataType::kNumberTypeUInt8}};
  DataType msCalibDataType = DataType::kNumberTypeFloat32;

  // callback parameters
  uint64_t op_begin_ = 0;
  int op_call_times_total_ = 0;
  float op_cost_total_ = 0.0f;
  std::map<std::string, std::pair<int, float>> op_times_by_type_;
  std::map<std::string, std::pair<int, float>> op_times_by_name_;
#ifdef ENABLE_ARM64
  int perf_fd = 0;
  int perf_fd2 = 0;
  float op_cost2_total_ = 0.0f;
  struct PerfCount zero_{};
  std::map<std::string, std::pair<int, struct PerfCount>> op_perf_by_type_;
  std::map<std::string, std::pair<int, struct PerfCount>> op_perf_by_name_;
#endif
  MSKernelCallBack before_call_back_ = nullptr;
  MSKernelCallBack after_call_back_ = nullptr;
  std::mt19937 random_engine_;
};
mindspore::Status RunBenchmark(Flag *flags);
mindspore::Status main_benchmark();
}  // namespace mindspore::lite
#endif  // MINNIE_BENCHMARK_BENCHMARK_H_
