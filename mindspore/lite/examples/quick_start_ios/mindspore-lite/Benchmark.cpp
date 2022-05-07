/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "Benchmark.hpp"

#include "TargetConditionals.h"
#include <CoreFoundation/CoreFoundation.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/types.h>
#include <mach/mach.h>
#include <mach/machine.h>
#include <mach/thread_act.h>
#include <cstdlib>
#include <algorithm>
#include <climits>
#include <ctime>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <fstream>
#include <string>
#include <unordered_map>
#include <functional>

namespace mindspore::lite {
namespace {
const int USEC = 1000 * 1000;

constexpr float kInputDataFloatMin = 0.1f;
constexpr double kInputDataDoubleMin = 0.1;
constexpr double kInputDataDoubleMax = 1.0;
constexpr int64_t kInputDataInt64Min = 0;
constexpr int64_t kInputDataInt64Max = 1;
constexpr int32_t kInputDataInt32Min = 0;
constexpr int32_t kInputDataInt32Max = 1;
constexpr int16_t kInputDataInt16Min = 0;
constexpr int16_t kInputDataInt16Max = 1;
constexpr int16_t kInputDataInt8Min = -127;
constexpr int16_t kInputDataInt8Max = 127;
constexpr int16_t kInputDataUint8Min = 0;
constexpr int16_t kInputDataUint8Max = 254;
constexpr int kPercentageDivisor = 100;
constexpr float kNumUsPerMs = 1000.;
constexpr int kColumnLen = 4;
constexpr int kPrintColNum = 5;
constexpr int kPrintRowLenMax = 100;
constexpr int kNumPrintMin = 5;

const std::unordered_map<DataType, std::string> data_type_map{
  {DataType::kTypeUnknown, "kTypeUnknown"},
  {DataType::kObjectTypeString, "kObjectTypeString"},
  {DataType::kObjectTypeList, "kObjectTypeList"},
  {DataType::kObjectTypeTuple, "kObjectTypeTuple"},
  {DataType::kObjectTypeTensorType, "kObjectTypeTensorType"},
  {DataType::kNumberTypeBegin, "kNumberTypeBegin"},
  {DataType::kNumberTypeBool, "kNumberTypeBool"},
  {DataType::kNumberTypeInt8, "kNumberTypeInt8"},
  {DataType::kNumberTypeInt16, "kNumberTypeInt16"},
  {DataType::kNumberTypeInt32, "kNumberTypeInt32"},
  {DataType::kNumberTypeInt64, "kNumberTypeInt64"},
  {DataType::kNumberTypeUInt8, "kNumberTypeUInt8"},
  {DataType::kNumberTypeUInt16, "kNumberTypeUInt16"},
  {DataType::kNumberTypeUInt32, "kNumberTypeUInt32"},
  {DataType::kNumberTypeUInt64, "kNumberTypeUInt64"},
  {DataType::kNumberTypeFloat16, "kNumberTypeFloat16"},
  {DataType::kNumberTypeFloat32, "kNumberTypeFloat32"},
  {DataType::kNumberTypeFloat64, "kNumberTypeFloat64"},
  {DataType::kNumberTypeEnd, "kNumberTypeEnd"},
  {DataType::kInvalidType, "kInvalidType"},
};

template <typename T>
std::string DataToString(void *data, size_t data_number, size_t print_len = 40) {
  if (data == nullptr) {
    return "Data of tensor is nullptr";
  }
  std::ostringstream oss;
  auto casted_data = static_cast<T *>(data);
  for (size_t i = 0; i < print_len && i < data_number; i++) {
    oss << " " << casted_data[i];
  }
  return oss.str();
}

std::string DumpMSTensor(MSTensor tensor) {
  if (tensor == nullptr) {
    return "Tensor is nullptr";
  }
  std::ostringstream oss;
  oss << " DataType: " << data_type_map.at(tensor.DataType());
  oss << " Shape:";
  for (auto &dim : tensor.Shape()) {
    oss << " " << dim;
  }
  oss << std::endl << "Data:";
  switch (tensor.DataType()) {
    case DataType::kNumberTypeFloat32: {
      oss << DataToString<float>(tensor.MutableData(), tensor.DataSize());
    } break;
    case DataType::kNumberTypeFloat16: {
      oss << DataToString<int16_t>(tensor.MutableData(), tensor.DataSize());
    } break;
    case DataType::kNumberTypeInt32: {
      oss << DataToString<int32_t>(tensor.MutableData(), tensor.DataSize());
    } break;
    case DataType::kNumberTypeInt16: {
      oss << DataToString<int16_t>(tensor.MutableData(), tensor.DataSize());
    } break;
    case DataType::kNumberTypeInt8: {
      oss << DataToString<int8_t>(tensor.MutableData(), tensor.DataSize());
    } break;
    default:
      oss << "Unsupported data type to print";
      break;
  }
  return oss.str();
}
static char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    std::cerr << "file is nullptr." << std::endl;
    return nullptr;
  }

  std::ifstream ifs(file);
  if (!ifs.good()) {
    std::cerr << "file: " << file << " is not exist." << std::endl;
    return nullptr;
  }

  if (!ifs.is_open()) {
    std::cerr << "file: " << file << " open failed." << std::endl;
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char[]> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    std::cerr << "malloc buf failed, file: " << file << std::endl;
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

uint64_t GetTimeUs() {
  uint64_t time;
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  time = static_cast<uint64_t>(tv.tv_sec) * USEC + tv.tv_usec;
  return time;
}
}  // namespace

static const char *DELIM_SLASH = "/";

void Benchmark::InitContext(const std::shared_ptr<Context> &context) {
  auto &device_list = context->MutableDeviceInfo();
  if (flags_->cpu_bind_mode_ != 0) {
    std::cout << "bind thread.";
    context->SetThreadAffinity(flags_->cpu_bind_mode_);
  } else {
    context->SetThreadAffinity(0);
  }
  auto cpu_device_info = std::make_shared<CPUDeviceInfo>();
  cpu_device_info->SetEnableFP16(flags_->enable_fp16_);
  context->SetThreadNum(flags_->num_threads_);
  device_list.push_back(cpu_device_info);
  return;
}

Status Benchmark::GenerateRandomData(size_t size, void *data, DataType data_type) {
  assert(data != nullptr);
  switch (data_type) {
    case DataType::kNumberTypeFloat32:
      FillInputData<float>(size, data, std::uniform_real_distribution<float>(kInputDataFloatMin, kInputDataFloatMin));
      break;
    case DataType::kNumberTypeFloat64:
      FillInputData<double>(size, data,
                            std::uniform_real_distribution<double>(kInputDataDoubleMin, kInputDataDoubleMax));
      break;
    case DataType::kNumberTypeInt64:
      FillInputData<int64_t>(size, data,
                             std::uniform_int_distribution<int64_t>(kInputDataInt64Min, kInputDataInt64Max));
      break;
    case DataType::kNumberTypeInt32:
      FillInputData<int32_t>(size, data,
                             std::uniform_int_distribution<int32_t>(kInputDataInt32Min, kInputDataInt32Max));
      break;
    case DataType::kNumberTypeInt16:
      FillInputData<int16_t>(size, data,
                             std::uniform_int_distribution<int16_t>(kInputDataInt16Min, kInputDataInt16Max));
      break;
    case DataType::kNumberTypeInt8:
      FillInputData<int8_t>(size, data, std::uniform_int_distribution<int8_t>(kInputDataInt8Min, kInputDataInt8Max));
      break;
    case DataType::kNumberTypeUInt8:
      FillInputData<uint8_t>(size, data,
                             std::uniform_int_distribution<uint8_t>(kInputDataUint8Min, kInputDataUint8Max));
      break;
    default:
      char *casted_data = static_cast<char *>(data);
      for (size_t i = 0; i < size; i++) {
        casted_data[i] = static_cast<char>(i);
      }
  }
  return kSuccess;
}

Status Benchmark::GenerateInputData() {
  for (auto tensor : ms_inputs_) {
    assert(tensor != nullptr);
    auto input_data = tensor.MutableData();
    if (input_data == nullptr) {
      std::cout << "MallocData for inTensor failed" << std::endl;
      return kLiteError;
    }
    Status status;
    if (tensor.DataType() == DataType::kObjectTypeString) {
      MSTensor *input = MSTensor::StringsToTensor(tensor.Name(), {"you're the best."});
      if (input == nullptr) {
        std::cout << "StringsToTensor failed" << std::endl;
        return kLiteError;
      }
      tensor = *input;
    } else {
      status = GenerateRandomData(tensor.DataSize(), input_data, tensor.DataType());
    }
    if (status != kSuccess) {
      std::cout << "GenerateRandomData for inTensor failed: " << status << std::endl;
      return status;
    }
  }
  return kSuccess;
}

Status Benchmark::LoadInput() {
  if (flags_->input_data_list_.empty()) {
    auto status = GenerateInputData();
    if (status != kSuccess) {
      std::cout << "Generate input data error " << status << std::endl;
      return status;
    }
  } else {
    auto status = ReadInputFile();
    if (status != kSuccess) {
      std::cout << "ReadInputFile error, " << status << std::endl;
      return status;
    }
  }
  return kSuccess;
}

Status Benchmark::ReadInputFile() {
  if (ms_inputs_.empty()) {
    return kSuccess;
  }
  if (this->flags_->in_data_type_ == kImage) {
    std::cout << "Not supported image input" << std::endl;
    return kLiteError;
  } else {
    for (size_t i = 0; i < flags_->input_data_list_.size(); i++) {
      auto cur_tensor = ms_inputs_.at(i);
      assert(cur_tensor != nullptr);
      size_t size;
      char *bin_buf = ReadFile(flags_->input_data_list_[i].c_str(), &size);
      if (bin_buf == nullptr) {
        std::cout << "ReadFile return nullptr" << std::endl;
        return kLiteError;
      }
      if (cur_tensor.DataType() == DataType::kObjectTypeString) {
        std::string str(bin_buf, size);
        MSTensor *input = MSTensor::StringsToTensor(cur_tensor.Name(), {str});
        if (input == nullptr) {
          std::cout << "StringsToTensor failed" << std::endl;
          delete[] bin_buf;
          return kLiteError;
        }
        cur_tensor = *input;
      } else {
        auto tensor_data_size = cur_tensor.DataSize();
        if (size != tensor_data_size) {
          std::cout << "Input binary file size error, required: " << tensor_data_size << ", in fact: " << size
                    << std::endl;
          delete[] bin_buf;
          return kLiteError;
        }
        auto input_data = cur_tensor.MutableData();
        if (input_data == nullptr) {
          std::cout << "input_data is nullptr." << std::endl;
          return kLiteError;
        }
        memcpy(input_data, bin_buf, tensor_data_size);
      }
      delete[] bin_buf;
    }
  }
  return kSuccess;
}

// calibData is FP32
Status Benchmark::ReadCalibData() {
  // read calib data
  std::ifstream in_file(flags_->benchmark_data_file_.c_str());
  if (!in_file.good()) {
    std::cout << "file: " << flags_->benchmark_data_file_ << " is not exist" << std::endl;
    return kLiteError;
  }

  if (!in_file.is_open()) {
    std::cout << "file: " << flags_->benchmark_data_file_ << " open failed" << std::endl;
    in_file.close();
    return kLiteError;
  }
  std::cout << "Start reading calibData file\n";
  std::string line;
  std::string tensor_name;
  while (!in_file.eof()) {
    getline(in_file, line);
    std::stringstream string_line1(line);
    size_t dim = 0;
    string_line1 >> tensor_name >> dim;
    std::vector<size_t> dims;
    for (size_t i = 0; i < dim; i++) {
      size_t tmp_dim;
      string_line1 >> tmp_dim;
      dims.push_back(tmp_dim);
    }
    auto ret = ReadTensorData(in_file, tensor_name, dims);
    if (ret != kSuccess) {
      std::cout << "Read tensor data failed, tensor name: " << tensor_name << std::endl;
      return kLiteError;
    }
  }
  in_file.close();
  std::cout << "Finish reading calibData file\n";
  return kSuccess;
}

Status Benchmark::ReadTensorData(std::ifstream &in_file_stream, const std::string &tensor_name,
                                 const std::vector<size_t> &dims) {
  std::string line;
  getline(in_file_stream, line);
  std::stringstream line_stream(line);
  if (this->benchmark_data_.find(tensor_name) != this->benchmark_data_.end()) {
    return kSuccess;
  }
  std::vector<float> data;
  std::vector<std::string> strings_data;
  size_t shape_size = std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<size_t>());
  auto tensor = model_.GetOutputByTensorName(tensor_name);
  if (tensor == nullptr) {
    std::cout << "Get tensor by name failed, " << tensor_name << " is not an output tensor.";
  }
  if (tensor.DataType() == DataType::kObjectTypeString) {
    strings_data.push_back(line);
    for (size_t i = 1; i < shape_size; i++) {
      getline(in_file_stream, line);
      strings_data.push_back(line);
    }
  } else {
    for (size_t i = 0; i < shape_size; i++) {
      float tmp_data;
      line_stream >> tmp_data;
      data.push_back(tmp_data);
    }
  }
  auto *check_tensor = new (std::nothrow) CheckTensor(dims, data, strings_data);
  if (check_tensor == nullptr) {
    std::cout << "New CheckTensor failed, tensor name: " << tensor_name << std::endl;
    return kLiteError;
  }
  this->benchmark_tensor_names_.push_back(tensor_name);
  this->benchmark_data_.insert(std::make_pair(tensor_name, check_tensor));
  return kSuccess;
}

Status Benchmark::CompareOutput() {
  std::cout << "================ Comparing Output data ================" << std::endl;
  float total_bias = 0;
  int total_size = 0;
  // check the output tensor name.
  if (this->benchmark_tensor_names_ != model_.GetOutputTensorNames()) {
    std::cout << "The output tensor name is wrong.";
    return kLiteError;
  }
  for (const auto &calib_tensor : benchmark_data_) {
    std::string tensor_name = calib_tensor.first;
    MSTensor tensor = model_.GetOutputByTensorName(tensor_name);
    if (tensor == nullptr) {
      std::cout << "Get tensor failed, tensor name: " << tensor_name;
      return kLiteError;
    }
    Status status;
    if (tensor.DataType() == DataType::kObjectTypeString) {
      std::vector<std::string> output_strings = MSTensor::TensorToStrings(tensor);
      status = CompareStringData(tensor_name, calib_tensor.second->strings_data, output_strings);
    } else {
      status = CompareDataGetTotalBiasAndSize(tensor_name, &tensor, &total_bias, &total_size);
    }
    if (status != kSuccess) {
      std::cout << "Error in CompareData" << std::endl;
      std::cout << "=======================================================" << std::endl << std::endl;
      return status;
    }
  }
  float mean_bias;
  if (total_size != 0) {
    mean_bias = ((total_bias / float_t(total_size)) * kPercentageDivisor);
  } else {
    mean_bias = 0;
  }

  std::cout << "Mean bias of all nodes/tensors: " << mean_bias << "%" << std::endl;
  std::cout << "=======================================================" << std::endl << std::endl;

  if (mean_bias > this->flags_->accuracy_threshold_) {
    std::cout << "Mean bias of all nodes/tensors is too big: " << mean_bias << "%" << std::endl;
    return kLiteError;
  }
  return kSuccess;
}

Status Benchmark::CompareStringData(const std::string &name, const std::vector<std::string> &calib_strings,
                                    const std::vector<std::string> &output_strings) {
  size_t compare_num = std::min(calib_strings.size(), output_strings.size());
  size_t print_num = std::min(compare_num, static_cast<size_t>(kNumPrintMin));

  std::cout << "Data of node " << name << " : " << std::endl;
  for (size_t i = 0; i < compare_num; i++) {
    if (i < print_num) {
      std::cout << "  " << output_strings[i] << std::endl;
    }
    if (calib_strings[i] != output_strings[i]) {
      std::cerr << "Compare failed, index: " << i << std::endl;
      return kLiteError;
    }
  }
  return kSuccess;
}

Status Benchmark::CompareDataGetTotalBiasAndSize(const std::string &name, mindspore::MSTensor *tensor,
                                                 float *total_bias, int *total_size) {
  float bias = 0;
  auto mutableData = tensor->MutableData();
  if (mutableData == nullptr) {
    std::cout << "mutableData is nullptr." << std::endl;
    return kLiteError;
  }
  switch (tensor->DataType()) {
    case DataType::kNumberTypeFloat32: {
      bias = CompareData<float>(name, tensor->Shape(), mutableData);
      break;
    }
    case DataType::kNumberTypeInt8: {
      bias = CompareData<int8_t>(name, tensor->Shape(), mutableData);
      break;
    }
    case DataType::kNumberTypeUInt8: {
      bias = CompareData<uint8_t>(name, tensor->Shape(), mutableData);
      break;
    }
    case DataType::kNumberTypeInt32: {
      bias = CompareData<int32_t>(name, tensor->Shape(), mutableData);
      break;
    }
    case DataType::kNumberTypeInt16: {
      bias = CompareData<int16_t>(name, tensor->Shape(), mutableData);
      break;
    }
    case DataType::kNumberTypeBool: {
      bias = CompareData<bool>(name, tensor->Shape(), mutableData);
      break;
    }
    default:
      std::cout << "Datatype " << data_type_map.at(tensor->DataType()) << " is not supported." << std::endl;
      return kLiteError;
  }
  if (bias < 0) {
    std::cout << "CompareData failed, name: " << name << std::endl;
    return kLiteError;
  }
  *total_bias += bias;
  *total_size += 1;
  return kSuccess;
}

Status Benchmark::MarkPerformance() {
  std::cout << "Running warm up loops..." << std::endl;
  std::vector<MSTensor> outputs;

  for (int i = 0; i < flags_->warm_up_loop_count_; i++) {
    auto status = model_.Predict(ms_inputs_, &outputs);
    if (status != kSuccess) {
      std::cerr << "Inference error " << std::endl;
      return status;
    }
  }

  std::cout << "Running benchmark loops..." << std::endl;
  uint64_t time_min = 1000000;
  uint64_t time_max = 0;
  uint64_t time_avg = 0;

  for (int i = 0; i < flags_->loop_count_; i++) {
    auto start = GetTimeUs();
    auto status = model_.Predict(ms_inputs_, &outputs, before_call_back_, after_call_back_);
    if (status != kSuccess) {
      std::cerr << "Inference error ";
      return kLiteError;
    }

    auto end = GetTimeUs();
    auto time = end - start;
    time_min = std::min(time_min, time);
    time_max = std::max(time_max, time);
    time_avg += time;
  }

  if (flags_->time_profiling_) {
    const std::vector<std::string> per_op_name = {"opName", "avg(ms)", "percent", "calledTimes", "opTotalTime"};
    const std::vector<std::string> per_op_type = {"opType", "avg(ms)", "percent", "calledTimes", "opTotalTime"};
    PrintResult(per_op_name, op_times_by_name_);
    PrintResult(per_op_type, op_times_by_type_);
#ifdef ENABLE_ARM64
  } else if (flags_->perf_profiling_) {
    if (flags_->perf_event_ == "CACHE") {
      const std::vector<std::string> per_op_name = {"opName", "cache ref(k)", "cache ref(%)", "miss(k)", "miss(%)"};
      const std::vector<std::string> per_op_type = {"opType", "cache ref(k)", "cache ref(%)", "miss(k)", "miss(%)"};
      PrintPerfResult(per_op_name, op_perf_by_name_);
      PrintPerfResult(per_op_type, op_perf_by_type_);
    } else if (flags_->perf_event_ == "STALL") {
      const std::vector<std::string> per_op_name = {"opName", "frontend(k)", "frontend(%)", "backendend(k)",
                                                    "backendend(%)"};
      const std::vector<std::string> per_op_type = {"opType", "frontend(k)", "frontend(%)", "backendend(k)",
                                                    "backendend(%)"};
      PrintPerfResult(per_op_name, op_perf_by_name_);
      PrintPerfResult(per_op_type, op_perf_by_type_);
    } else {
      const std::vector<std::string> per_op_name = {"opName", "cycles(k)", "cycles(%)", "ins(k)", "ins(%)"};
      const std::vector<std::string> per_op_type = {"opType", "cycles(k)", "cycles(%)", "ins(k)", "ins(%)"};
      PrintPerfResult(per_op_name, op_perf_by_name_);
      PrintPerfResult(per_op_type, op_perf_by_type_);
    }
#endif
  }

  if (flags_->loop_count_ > 0) {
    time_avg /= flags_->loop_count_;
    std::cout << "Model = " << flags_->model_file_.substr(flags_->model_file_.find_last_of(DELIM_SLASH) + 1).c_str()
              << ", NumThreads = " << flags_->num_threads_ << ", MinRunTime = " << time_min / 1000.0f
              << ", MaxRuntime = " << time_max / 1000.0f << ", AvgRunTime = " << time_avg / 1000.0f;
    printf("Model = %s, NumThreads = %d, MinRunTime = %f ms, MaxRuntime = %f ms, AvgRunTime = %f ms\n",
           flags_->model_file_.substr(flags_->model_file_.find_last_of(DELIM_SLASH) + 1).c_str(), flags_->num_threads_,
           time_min / 1000.0f, time_max / 1000.0f, time_avg / 1000.0f);
  }
  return kSuccess;
}

Status Benchmark::MarkAccuracy() {
  auto status = PrintInputData();
  if (status != kSuccess) {
    std::cout << "PrintInputData error " << status << std::endl;
    return status;
  }
  std::vector<MSTensor> outputs;
  status = model_.Predict(ms_inputs_, &outputs, before_call_back_, after_call_back_);
  if (status != kSuccess) {
    std::cout << "Inference error " << status << std::endl;
    return status;
  }
  status = ReadCalibData();
  if (status != kSuccess) {
    std::cout << "Read calib data error " << status << std::endl;
    return status;
  }
  status = CompareOutput();
  if (status != kSuccess) {
    std::cout << "Compare output error " << status << std::endl;
    return status;
  }
  return kSuccess;
}

Status Benchmark::PrintInputData() {
  for (size_t i = 0; i < ms_inputs_.size(); i++) {
    auto input = ms_inputs_[i];
    auto tensor_data_type = input.DataType();
    std::cout << "InData" << i << ": ";
    if (tensor_data_type == DataType::kObjectTypeString) {
      std::vector<std::string> output_strings = MSTensor::TensorToStrings(input);
      size_t print_num = std::min(output_strings.size(), static_cast<size_t>(20));
      for (size_t j = 0; j < print_num; j++) {
        std::cout << output_strings[j] << std::endl;
      }
      continue;
    }
    size_t print_num = std::min(input.DataSize(), static_cast<size_t>(20));
    const void *in_data = input.MutableData();
    if (in_data == nullptr) {
      std::cout << "in_data is nullptr.\n";
      return kLiteError;
    }

    for (size_t j = 0; j < print_num; j++) {
      if (tensor_data_type == DataType::kNumberTypeFloat32) {
        std::cout << static_cast<const float *>(in_data)[j] << " ";
      } else if (tensor_data_type == DataType::kNumberTypeInt8) {
        std::cout << static_cast<const int8_t *>(in_data)[j] << " ";
      } else if (tensor_data_type == DataType::kNumberTypeUInt8) {
        std::cout << static_cast<const uint8_t *>(in_data)[j] << " ";
      } else if (tensor_data_type == DataType::kNumberTypeInt32) {
        std::cout << static_cast<const int32_t *>(in_data)[j] << " ";
      } else if (tensor_data_type == DataType::kNumberTypeInt64) {
        std::cout << static_cast<const int64_t *>(in_data)[j] << " ";
      } else if (tensor_data_type == DataType::kNumberTypeBool) {
        std::cout << static_cast<const bool *>(in_data)[j] << " ";
      } else {
        std::cout << "Datatype is not supported.";
        return kLiteError;
      }
    }
    std::cout << std::endl;
  }
  return kSuccess;
}

Status Benchmark::RunBenchmark() {
  auto start_prepare_time = GetTimeUs();
  // Load graph
  std::string model_name = flags_->model_file_.substr(flags_->model_file_.find_last_of(DELIM_SLASH) + 1);

  std::cout << "start reading model file" << std::endl;
  size_t size = 0;
  char *model_buf = ReadFile(flags_->model_file_.c_str(), &size);
  if (model_buf == nullptr) {
    std::cerr << "Read model file failed while running " << model_name.c_str() << std::endl;
    return kLiteError;
  }
  auto context = std::make_shared<Context>();
  if (context == nullptr) {
    delete[](model_buf);
    std::cerr << "New context failed while running " << model_name.c_str() << std::endl;
    return kLiteError;
  }
  InitContext(context);
  auto build_ret = model_.Build(model_buf, size, kMindIR, context);
  delete[](model_buf);
  if (build_ret != kSuccess) {
    std::cout << "Build model failed " << build_ret << std::endl;
  }
  if (!flags_->resize_dims_.empty()) {
    auto ret = model_.Resize(model_.GetInputs(), flags_->resize_dims_);
    if (ret != kSuccess) {
      std::cout << "Input tensor resize failed." << std::endl;
      return ret;
    }
  }

  ms_inputs_ = model_.GetInputs();
  auto end_prepare_time = GetTimeUs();
  std::cout << "PrepareTime = " << static_cast<float>(end_prepare_time - start_prepare_time) / kNumUsPerMs << " ms"
            << std::endl;

  // Load input
  std::cout << "start generate input data\n";
  auto status = LoadInput();
  if (status != kSuccess) {
    std::cout << "Generate input data error";
    return status;
  }
  if (!flags_->benchmark_data_file_.empty()) {
    status = MarkAccuracy();
    for (auto &data : benchmark_data_) {
      data.second->shape.clear();
      data.second->data.clear();
      delete data.second;
      data.second = nullptr;
    }
    benchmark_data_.clear();
    if (status != kSuccess) {
      std::cout << "Run MarkAccuracy error: " << status << std::endl;
      return status;
    }
  } else {
    status = MarkPerformance();
    if (status != kSuccess) {
      std::cout << "Run MarkPerformance error: " << status << std::endl;
      return status;
    }
  }
  return kSuccess;
}

Status Benchmark::InitTimeProfilingCallbackParameter() {
  // before callback
  before_call_back_ = [&](const std::vector<MSTensor> &before_inputs, const std::vector<MSTensor> &before_outputs,
                          const MSCallBackParam &call_param) {
    if (before_inputs.empty()) {
      std::cout << "The num of beforeInputs is empty\n";
    }
    if (before_outputs.empty()) {
      std::cout << "The num of beforeOutputs is empty\n";
    }
    if (op_times_by_type_.find(call_param.node_type) == op_times_by_type_.end()) {
      op_times_by_type_.insert(std::make_pair(call_param.node_type, std::make_pair(0, 0.0f)));
    }
    if (op_times_by_name_.find(call_param.node_name) == op_times_by_name_.end()) {
      op_times_by_name_.insert(std::make_pair(call_param.node_name, std::make_pair(0, 0.0f)));
    }

    op_call_times_total_++;
    op_begin_ = GetTimeUs();
    return kSuccess;
  };

  // after callback
  after_call_back_ = [&](const std::vector<MSTensor> &after_inputs, const std::vector<MSTensor> &after_outputs,
                         const MSCallBackParam &call_param) {
    uint64_t opEnd = GetTimeUs();

    if (after_inputs.empty()) {
      std::cout << "The num of after inputs is empty";
    }
    if (after_outputs.empty()) {
      std::cout << "The num of after outputs is empty";
    }

    float cost = static_cast<float>(opEnd - op_begin_) / 1000.0f;
    op_cost_total_ += cost;
    op_times_by_type_[call_param.node_type].first++;
    op_times_by_type_[call_param.node_type].second += cost;
    op_times_by_name_[call_param.node_name].first++;
    op_times_by_name_[call_param.node_name].second += cost;
    return kSuccess;
  };
  return kSuccess;
}

Status Benchmark::InitPerfProfilingCallbackParameter() {
#ifndef ENABLE_ARM64
  std::cout << "Only support perf_profiling on arm64.";
  return kLiteError;
#else
  struct perf_event_attr pe, pe2;
  memset(&pe, 0, sizeof(struct perf_event_attr));
  memset(&pe2, 0, sizeof(struct perf_event_attr));
  pe.type = PERF_TYPE_HARDWARE;
  pe2.type = PERF_TYPE_HARDWARE;
  pe.size = sizeof(struct perf_event_attr);
  pe2.size = sizeof(struct perf_event_attr);
  pe.disabled = 1;
  pe2.disabled = 1;
  pe.exclude_kernel = 1;   // don't count kernel
  pe2.exclude_kernel = 1;  // don't count kernel
  pe.exclude_hv = 1;       // don't count hypervisor
  pe2.exclude_hv = 1;      // don't count hypervisor
  pe.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID;
  pe2.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID;
  if (flags_->perf_event_ == "CACHE") {
    pe.config = PERF_COUNT_HW_CACHE_REFERENCES;
    pe2.config = PERF_COUNT_HW_CACHE_MISSES;
  } else if (flags_->perf_event_ == "STALL") {
    pe.config = PERF_COUNT_HW_STALLED_CYCLES_FRONTEND;
    pe2.config = PERF_COUNT_HW_STALLED_CYCLES_BACKEND;
  } else {
    pe.config = PERF_COUNT_HW_CPU_CYCLES;
    pe2.config = PERF_COUNT_HW_INSTRUCTIONS;
  }
  perf_fd = syscall(__NR_perf_event_open, pe, 0, -1, -1, 0);
  if (perf_fd == -1) {
    std::cout << "Failed to open perf event " << pe.config;
    return kLiteError;
  }
  perf_fd2 = syscall(__NR_perf_event_open, pe2, 0, -1, perf_fd, 0);
  if (perf_fd2 == -1) {
    std::cout << "Failed to open perf event " << pe2.config;
    return kLiteError;
  }
  zero_.value[0] = 0;
  zero_.value[1] = 0;
  // before callback
  before_call_back_ = [&](const std::vector<MSTensor> &before_inputs, const std::vector<MSTensor> &before_outputs,
                          const MSCallBackParam &call_param) {
    if (before_inputs.empty()) {
      std::cout << "The num of beforeInputs is empty";
    }
    if (before_outputs.empty()) {
      std::cout << "The num of beforeOutputs is empty";
    }
    if (op_perf_by_type_.find(call_param.node_type) == op_perf_by_type_.end()) {
      op_perf_by_type_.insert(std::make_pair(call_param.node_type, std::make_pair(0, zero_)));
    }
    if (op_perf_by_name_.find(call_param.node_name) == op_perf_by_name_.end()) {
      op_perf_by_name_.insert(std::make_pair(call_param.node_name, std::make_pair(0, zero_)));
    }

    op_call_times_total_++;
    ioctl(perf_fd, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
    ioctl(perf_fd, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    return kSuccess;
  };

  // after callback
  after_call_back_ = [&](const std::vector<MSTensor> &after_inputs, const std::vector<MSTensor> &after_outputs,
                         const MSCallBackParam &call_param) {
    struct PerfResult res;
    ioctl(perf_fd, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    read(perf_fd, &res, sizeof(struct PerfResult));

    if (after_inputs.empty()) {
      std::cout << "The num of after inputs is empty";
    }
    if (after_outputs.empty()) {
      std::cout << "The num of after outputs is empty";
    }
    float cost1 = static_cast<float>(res.values[0].value);
    float cost2 = static_cast<float>(res.values[1].value);
    op_cost_total_ += cost1;
    op_cost2_total_ += cost2;
    op_perf_by_type_[call_param.node_type].first++;
    op_perf_by_type_[call_param.node_type].second.value[0] += cost1;
    op_perf_by_type_[call_param.node_type].second.value[1] += cost2;
    op_perf_by_name_[call_param.node_name].first++;
    op_perf_by_name_[call_param.node_name].second.value[0] += cost1;
    op_perf_by_name_[call_param.node_name].second.value[1] += cost2;
    return kSuccess;
  };
#endif
}

Status Benchmark::InitDumpProfilingCallbackParameter() {
  // before callback
  before_call_back_ = [&](const std::vector<MSTensor> &before_inputs, const std::vector<MSTensor> &before_outputs,
                          const MSCallBackParam &call_param) { return kSuccess; };

  // after callback
  after_call_back_ = [&](const std::vector<MSTensor> &after_inputs, const std::vector<MSTensor> &after_outputs,
                         const MSCallBackParam &call_param) {
    std::cout << "================================================================" << std::endl;
    std::cout << call_param.node_name << " inputs : " << std::endl;
    for (auto ms_tensor : after_inputs) {
      std::cout << DumpMSTensor(ms_tensor) << std::endl;
    }
    std::cout << "----------------------------------------------------------------" << std::endl;
    std::cout << call_param.node_name << " outputs : " << std::endl;
    for (const auto ms_tensor : after_outputs) {
      std::cout << DumpMSTensor(ms_tensor) << std::endl;
    }
    std::cout << "================================================================" << std::endl;
    return kSuccess;
  };
  return kSuccess;
}

Status Benchmark::InitCallbackParameter() {
  Status ret;
  if (flags_->time_profiling_) {
    ret = InitTimeProfilingCallbackParameter();
  } else if (flags_->perf_profiling_) {
    ret = InitPerfProfilingCallbackParameter();
  } else if (flags_->dump_profiling_) {
    ret = InitDumpProfilingCallbackParameter();
  }
  return ret;
}

Status Benchmark::Init() {
  std::cout << "ModelPath = " << this->flags_->model_file_ << std::endl;
  std::cout << "InDataPath = " << this->flags_->in_data_file_ << std::endl;
  std::cout << "InDataType = " << this->flags_->in_data_type_in_ << std::endl;
  std::cout << "LoopCount = " << this->flags_->loop_count_ << std::endl;
  std::cout << "DeviceType = " << this->flags_->device_ << std::endl;
  std::cout << "AccuracyThreshold = " << this->flags_->accuracy_threshold_ << std::endl;
  std::cout << "WarmUpLoopCount = " << this->flags_->warm_up_loop_count_ << std::endl;
  std::cout << "NumThreads = " << this->flags_->num_threads_ << std::endl;
  std::cout << "Fp16Priority = " << this->flags_->enable_fp16_ << std::endl;
  std::cout << "calibDataPath = " << this->flags_->benchmark_data_file_ << std::endl;
  if (this->flags_->loop_count_ < 1) {
    std::cout << "LoopCount:" << this->flags_->loop_count_ << " must be greater than 0" << std::endl;
    return kLiteError;
  }

  if (this->flags_->num_threads_ < 1) {
    std::cerr << "numThreads:" << this->flags_->num_threads_ << " must be greater than 0" << std::endl;
    return kLiteError;
  }
  static std::vector<std::string> CPU_BIND_MODE_MAP = {"NO_BIND", "HIGHER_CPU", "MID_CPU"};
  if (this->flags_->cpu_bind_mode_ >= 1) {
    std::cout << "cpuBindMode = " << CPU_BIND_MODE_MAP[this->flags_->cpu_bind_mode_] << std::endl;
  } else {
    std::cout << "cpuBindMode = NO_BIND" << std::endl;
  }

  this->flags_->in_data_type_ = this->flags_->in_data_type_in_ == "img" ? kImage : kBinary;

  if (!flags_->benchmark_data_type_.empty()) {
    if (data_type_map_.find(flags_->benchmark_data_type_) == data_type_map_.end()) {
      return kLiteError;
    }
    msCalibDataType = data_type_map_.at(flags_->benchmark_data_type_);
    std::cout << "CalibDataType = " << flags_->benchmark_data_type_.c_str() << std::endl;
  }

  if (flags_->model_file_.empty()) {
    std::cerr << "modelPath is required" << std::endl;
    return kLiteError;
  }
  if (!flags_->resize_dims_.empty() && !flags_->input_data_list_.empty() &&
      flags_->resize_dims_.size() != flags_->input_data_list_.size()) {
    std::cout << "Size of input resizeDims should be equal to size of input inDataPath";
    std::cerr << "Size of input resizeDims should be equal to size of input inDataPath" << std::endl;
    return kLiteError;
  }

  if (flags_->device_ != "CPU" && flags_->device_ != "GPU" && flags_->device_ != "NPU") {
    std::cerr << "Device type:" << flags_->device_ << " is not supported." << std::endl;
    return kLiteError;
  }

  if (flags_->time_profiling_ && flags_->perf_profiling_) {
    std::cout << "time_profiling is enabled, will not run perf_profiling.\n";
  }
  auto status = InitCallbackParameter();
  if (status != kSuccess) {
    std::cerr << "Init callback Parameter failed." << std::endl;
    return kLiteError;
  }

  return kSuccess;
}

Status Benchmark::PrintResult(const std::vector<std::string> &title,
                              const std::map<std::string, std::pair<int, float>> &result) {
  std::vector<size_t> columnLenMax(kPrintColNum);
  std::vector<std::vector<std::string>> rows;

  for (auto &iter : result) {
    char stringBuf[kPrintColNum][kPrintRowLenMax] = {};
    std::vector<std::string> columns;
    size_t len = 0;
    int index = 0;
    len = iter.first.size();
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.push_back(iter.first);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%f",
                   iter.second.second / static_cast<float>(flags_->loop_count_));
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%f", iter.second.second / op_cost_total_);
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%d", iter.second.first);
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%f", iter.second.second);
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    rows.push_back(columns);
  }

  printf("-------------------------------------------------------------------------\n");
  for (int i = 0; i < kPrintColNum; i++) {
    auto printBuf = title[i];
    if (printBuf.size() > columnLenMax.at(i)) {
      columnLenMax.at(i) = printBuf.size();
    }
    printBuf.resize(columnLenMax.at(i), ' ');
    printf("%s\t", printBuf.c_str());
  }
  printf("\n");
  for (auto &row : rows) {
    for (int j = 0; j < kPrintColNum; j++) {
      auto printBuf = row[j];
      printBuf.resize(columnLenMax.at(j), ' ');
      printf("%s\t", printBuf.c_str());
    }
    printf("\n");
  }
  return kSuccess;
}

#ifdef ENABLE_ARM64
Status Benchmark::PrintPerfResult(const std::vector<std::string> &title,
                                  const std::map<std::string, std::pair<int, struct PerfCount>> &result) {
  std::vector<size_t> columnLenMax(kPrintColNum);
  std::vector<std::vector<std::string>> rows;

  for (auto &iter : result) {
    char stringBuf[kPrintColNum][kPrintRowLenMax] = {};
    std::vector<std::string> columns;
    size_t len = 0;
    int index = 0;
    len = iter.first.size();
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.push_back(iter.first);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%f",
                   iter.second.second / static_cast<float>(flags_->loop_count_));
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%f", iter.second.second / op_cost_total_);
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%d", iter.second.first);
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    index++;
    len = snprintf(stringBuf[index], sizeof(stringBuf[index]), "%f", iter.second.second);
    if (len > columnLenMax.at(index)) {
      columnLenMax.at(index) = len + kColumnLen;
    }
    columns.emplace_back(stringBuf[index]);

    rows.push_back(columns);
  }

  printf("-------------------------------------------------------------------------\n");
  for (int i = 0; i < kPrintColNum; i++) {
    auto printBuf = title[i];
    if (printBuf.size() > columnLenMax.at(i)) {
      columnLenMax.at(i) = printBuf.size();
    }
    printBuf.resize(columnLenMax.at(i), ' ');
    printf("%s\t", printBuf.c_str());
  }
  printf("\n");
  for (auto &row : rows) {
    for (int j = 0; j < kPrintColNum; j++) {
      auto printBuf = row[j];
      printBuf.resize(columnLenMax.at(j), ' ');
      printf("%s\t", printBuf.c_str());
    }
    printf("\n");
  }
  return kSuccess;
}
#endif

Benchmark::~Benchmark() {
  for (const auto &iter : this->benchmark_data_) {
    delete (iter.second);
  }
  this->benchmark_data_.clear();
}

Status RunBenchmark(Flag *flags) {
  Benchmark benchmark(flags);
  Status status = benchmark.Init();
  if (status != kSuccess) {
    std::cout << "Benchmark init Error : " << status << std::endl;
    return kLiteError;
  }
  status = benchmark.RunBenchmark();
  if (status != kSuccess) {
    std::cout << "Run Benchmark Failed : " << status << std::endl;
    return kLiteError;
  }
  std::cout << "Run Benchmark  Success." << std::endl;
  return kSuccess;
}

Status main_benchmark() {
  // ios system
  auto bundle = CFBundleGetMainBundle();
  auto url = CFBundleCopyBundleURL(bundle);
  auto str = CFURLCopyFileSystemPath(url, kCFURLPOSIXPathStyle);
  CFRelease(url);
  auto cstring = CFStringGetCStringPtr(str, kCFStringEncodingUTF8);
  CFRelease(str);

  // define flag
  struct Flag flags;
  flags.model_file_ = std::string(cstring) + "/test_model.ms";
  flags.benchmark_data_file_ = std::string(cstring) + "/test_model.ms.out";
  flags.input_data_list_ = {std::string(cstring) + "/test_model.ms.bin"};
  flags.num_threads_ = 2;

  auto ret = RunBenchmark(&flags);
  return ret;
}
}  // namespace mindspore::lite
