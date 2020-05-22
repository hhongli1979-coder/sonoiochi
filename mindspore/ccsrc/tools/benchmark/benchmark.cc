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

#define __STDC_FORMAT_MACROS
#include <cinttypes>
#undef __STDC_FORMAT_MACROS
//#include <random>
//#include <algorithm>
#include "tools/benchmark/benchmark.h"
//#include "tools/common/common.h"
#include "include/inference.h"
//#include "utils/context/ms_context.h"
//#include "utils/log_adapter.h"

namespace mindspore {
namespace minnie {
//int Benchmark::GenerateRandomData(size_t size, void *data) {
//  MS_ASSERT(data != nullptr);
//  char *castedData = static_cast<char *>(data);
//  for (size_t i = 0; i < size; i++) {
//    castedData[i] = char(i);
//  }
//  return 0;
//}
//
//int Benchmark::GenerateInputData() {
//  for (auto tensor : msInputs) {
//    MS_ASSERT(tensor != nullptr);
////    auto ret = tensor->MallocData();
////    if (ret != 0) {
////      MS_LOG(ERROR) << "MallocData for inTensor failed %d", ret;
////      return ret;
////    }
////    MS_ASSERT(tensor->GetData() != nullptr);
////    auto tensorByteSize = tensor->GetDataSize();
////    auto status = GenerateRandomData(tensorByteSize, tensor->GetData());
////    if (status != 0) {
////      MS_LOG(ERROR) << "GenerateRandomData for inTensor failed %d", status;
////      return status;
////    }
//  }
//  return 0;
//}
//
//void BenchmarkFlags::InitInputDataList() {
//  char *input_list = (char *)this->inDataPath.c_str();
//  char *cur_input;
//  const char *split_c = ",";
//  cur_input = strtok(input_list, split_c);
//  while (cur_input) {
//    input_data_list.emplace_back(cur_input);
//    cur_input = strtok(nullptr, split_c);
//  }
//}
//
//void BenchmarkFlags::InitResizeDimsList() {
//  std::string content;
//  content = this->resizeDimsIn;
//  std::vector<int64_t> shape;
//  auto shapeStrs = StringSplit(content, std::string(DELIM_COLON));
//  for (const auto &shapeStr : shapeStrs) {
//    shape.clear();
//    auto dimStrs = StringSplit(shapeStr, std::string(DELIM_COMMA));
//    std::cout << "Resize Dims: ";
//    for (const auto &dimStr : dimStrs) {
//      std::cout << dimStr << " ";
//      shape.emplace_back(static_cast<int64_t>(std::stoi(dimStr)));
//    }
//    std::cout << std::endl;
//    this->resizeDims.emplace_back(shape);
//  }
//}
//
//int Benchmark::LoadInput() {
//  if (_flags->resizeDims.empty()) {
////    msInputs = session->GetInput();
//  } else {
//    for (size_t i = 0; i < _flags->resizeDims.size(); i++) {
//      auto &shape = _flags->resizeDims.at(i);
////      auto *tensor = new Tensor(DataType_DT_FLOAT, shape, Format_NCHW, nullptr);
////      msInputs.emplace_back(tensor);
//    }
//  }
//
//  if (_flags->inDataPath.empty()) {
//    auto status = GenerateInputData();
//    if (status != 0) {
//      MS_LOG(ERROR) << "Generate input data error " << status;
//      return status;
//    }
//  } else {
//    auto status = ReadInputFile();
//    if (status != 0) {
//      MS_LOG(ERROR) << "ReadInputFile error, " << status;
//      return status;
//    }
//  }
//  return 0;
//}
//
//int Benchmark::ReadInputFile() {
//  if (msInputs.empty()) {
//    return 0;
//  }
//
//  if (this->_flags->inDataType == kImage) {
////    Tensor *inTensor = msInputs.at(0);
////    int cvFlags;
////    if (inTensor->Channel() == 3) {
////      cvFlags = 0;  // cv::IMREAD_COLOR;
////    } else if (inTensor->Channel() == 1) {
////      cvFlags = 1;  // cv::IMREAD_GRAYSCALE;
////    } else {
////      MS_LOG(ERROR) << "Image mode only support imgChannel == 1 or 3, imgChannel : %lld", (long long)inTensor->Channel();
////      return RET_PARAM_INVALID;
////    }
//    // todo fill inTensor->GetData()
//  } else {
//    for (auto i = 0; i < _flags->input_data_list.size(); i++) {
////      Tensor *cur_tensor = msInputs.at(i);
////      MS_ASSERT(cur_tensor != nullptr);
////      size_t size;
////      char *binBuf = ReadFile(_flags->input_data_list[i].c_str(), &size);
////      auto tensorDataSize = cur_tensor->GetDataSize();
////      if (size != tensorDataSize) {
////        MS_LOG(ERROR) << "Input binary file size error, required: %zu, in fact: %zu", tensorDataSize, size;
////        return RET_ERROR;
////      }
////      cur_tensor->SetData(binBuf);
////      binBuf = nullptr;
//    }
//  }
//  return 0;
//}
//
//// calibData is FP32
//int Benchmark::ReadCalibData() {
//  const char *calibDataPath = _flags->calibDataPath.c_str();
//  // read calib data
//  std::ifstream inFile(calibDataPath);
//  if (!inFile.good()) {
//    MS_LOG(ERROR) << "file: " << calibDataPath << " is not exist";
//    return 1;
//  }
//
//  if (!inFile.is_open()) {
//    MS_LOG(ERROR) << "file: " << calibDataPath << " open failed";
//    inFile.close();
//    return 1;
//  }
//
//  std::string line;
//  size_t shapeSize;
//  size_t dim;
//
//  MS_LOG(INFO) << "Start reading calibData file";
//  std::string tensorName;
//  while (!inFile.eof()) {
//    getline(inFile, line);
//    std::stringstream stringLine1(line);
//    dim = 0;
//    stringLine1 >> tensorName >> dim;
//    std::vector<size_t> dims;
//    shapeSize = 1;
//    for (size_t i = 0; i < dim; i++) {
//      size_t tmpDim;
//      stringLine1 >> tmpDim;
//      dims.push_back(tmpDim);
//      shapeSize *= tmpDim;
//    }
//
//    getline(inFile, line);
//    std::stringstream stringLine2(line);
//    std::vector<float> tensorData;
//    for (size_t i = 0; i < shapeSize; i++) {
//      float tmpData;
//      stringLine2 >> tmpData;
//      tensorData.push_back(tmpData);
//    }
//
//    auto *checkTensor = new CheckTensor(dims, tensorData);
//    this->calibData.insert(std::make_pair(tensorName, checkTensor));
//  }
//  inFile.close();
//  MS_LOG(INFO) << "Finish reading calibData file";
//  return 0;
//}
//
//// tensorData need to be converter first
//float Benchmark::CompareData(std::string &nodeName, std::vector<int64_t> msShape, float *msTensorData) {
//  auto iter = this->calibData.find(nodeName);
//  if (iter != this->calibData.end()) {
//    std::vector<size_t> castedMSShape;
//    size_t shapeSize = 1;
//    for (int64_t dim : msShape) {
//      castedMSShape.push_back(size_t(dim));
//      shapeSize *= dim;
//    }
//
//    CheckTensor *calibTensor = iter->second;
//    if (calibTensor->shape != castedMSShape) {
//      std::ostringstream oss;
//      oss << "Shape of mslite output(";
//      for (auto dim : castedMSShape) {
//        oss << dim << ",";
//      }
//      oss << ") and shape source model output(";
//      for (auto dim : calibTensor->shape) {
//        oss << dim << ",";
//      }
//      oss << ") are different";
//      MS_LOG(ERROR) << "%s", oss.str().c_str();
//      return -1;
//    }
//
//    float meanError = 0;
//    size_t errorCount = 0;
//    std::cout << "Data of node " << nodeName << " : ";
//    for (size_t j = 0; j < shapeSize; j++) {
//      if (j < 50) {
//        std::cout << msTensorData[j] << " ";
//      }
//      auto tolerance = absoluteTolerance + relativeTolerance * fabs(calibTensor->data.at(j));
//      auto absoluteError = fabs(msTensorData[j] - calibTensor->data.at(j));
//      if (absoluteError > tolerance) {
//        // just assume that atol = rtol
//        meanError += absoluteError / (fabs(calibTensor->data.at(j)) + 1);
//        errorCount++;
//      }
//    }
//    std::cout << std::endl;
//    if (meanError > 0.0f) {
//      meanError /= errorCount;
//    }
//
//    if (meanError <= 0.0000001) {
//      std::cout << "Mean bias of node " << nodeName << " : 0%" << std::endl;
//    } else {
//      std::cout << "Mean bias of node " << nodeName << " : " << meanError * 100 << "%" << std::endl;
//    }
//    return meanError;
//  } else {
//    MS_LOG(INFO) << "%s is not in Source Model output", nodeName.c_str();
//    return -1;
//  }
//}
//
//int Benchmark::CompareOutput(const std::map<std::string, std::vector<tensor::TensorPtr *>> &msOutputs) {
//  std::cout << "================ Comparing Output data ================" << std::endl;
//  float totalBias = 0;
//  int totalSize = 0;
//  bool hasError = false;
////  for (const auto &msOutput : msOutputs) {
////    std::string nodeName = msOutput.first;
////    auto tensors = msOutput.second;
////    for (auto tensor : tensors) {
////      MS_ASSERT(tensor->GetDataType() == DataType_DT_FLOAT);
////      MS_ASSERT(tensor->GetData() != nullptr);
////      float bias = CompareData(nodeName, tensor->GetDims(), static_cast<float *>(tensor->GetData()));
////      if (bias >= 0) {
////        totalBias += bias;
////        totalSize++;
////      } else {
////        hasError = true;
////        break;
////      }
////    }
////  }
//
//  if (!hasError) {
//    float meanBias;
//    if (totalSize != 0) {
//      meanBias = totalBias / totalSize * 100;
//    } else {
//      meanBias = 0;
//    }
//
//    std::cout << "Mean bias of all nodes: " << meanBias << "%" << std::endl;
//    std::cout << "=======================================================" << std::endl << std::endl;
//
//    if (meanBias > this->_flags->accuracyThreshold) {
//      MS_LOG(ERROR) << "Mean bias of all nodes is too big: " << meanBias << "%%";
//      return 1;
//    } else {
//      return 0;
//    }
//  } else {
//    MS_LOG(ERROR) << "Error in CompareData";
//    std::cout << "=======================================================" << std::endl << std::endl;
//    return 1;
//  }
//}
//
//int Benchmark::MarkPerformance() {
//  MS_LOG(INFO) << "Running warm up loops...";
//  for (int i = 0; i < _flags->warmUpLoopCount; i++) {
////    auto status = session->Run(msInputs);
////    if (status != 0) {
////      MS_LOG(ERROR) << "Inference error %d", status;
////      return status;
////    }
////    auto msOutputs = session->GetAllOutput();
////    for (auto &msOutput : msOutputs) {
////      for (auto &outputTensor : msOutput.second) {
////        delete outputTensor;
////      }
////    }
////    msOutputs.clear();
//  }
//
//  MS_LOG(INFO) << "Running benchmark loops...";
//  uint64_t timeMin = 1000000;
//  uint64_t timeMax = 0;
//  uint64_t timeAvg = 0;
//
//  for (int i = 0; i < _flags->loopCount; i++) {
////    session->BindThread(true);
//    auto start = GetTimeUs();
////    auto status = session->Run(msInputs);
////    if (status != 0) {
////      MS_LOG(ERROR) << "Inference error %d", status;
////      return status;
////    }
//
//    auto end = GetTimeUs();
//    auto time = end - start;
//    timeMin = std::min(timeMin, time);
//    timeMax = std::max(timeMax, time);
//    timeAvg += time;
//
////    msOutputs = session->GetAllOutput();
////    if (cleanData) {
////      for (auto &msOutput : msOutputs) {
////        for (auto &outputTensor : msOutput.second) {
////          delete outputTensor;
////        }
////      }
////      msOutputs.clear();
////    }
//
////    session->BindThread(false);
//  }
//  if (_flags->loopCount > 0) {
//    timeAvg /= _flags->loopCount;
////    MS_LOG(INFO) << "CSV:%s:%d:%f:%f:%f\n", _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(,
////            _flags->numThreads, timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);
////    MS_LOG(INFO) <<"Modle = %s, numThreads = %d, MinRunTime = %f ms, MaxRuntime = %f ms, AvgRunTime = %f ms",
////            _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(), _flags->numThreads,
////            timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f;
//
//    printf("CSV:%s:%d:%f:%f:%f\n", _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(),
//           _flags->numThreads, timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);
//    printf("Modle = %s, numThreads = %d, MinRunTime = %f ms, MaxRuntime = %f ms, AvgRunTime = %f ms\n",
//           _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(), _flags->numThreads,
//           timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);
//  }
//  return 0;
//}
//
//int Benchmark::MarkAccuracy() {
//  MS_LOG(INFO) << "MarkAccuracy";
//  for (size_t i = 0; i < msInputs.size(); i++) {
////    auto inData = reinterpret_cast<float *>(msInputs.at(i)->GetData());
////    std::cout << "InData" << i << ": ";
////    for (size_t i = 0; i < 20; i++) {
////      std::cout << inData[i] << " ";
////    }
//    std::cout << std::endl;
//  }
////  auto status = session->Run(msInputs);
////  if (status != 0) {
////    MS_LOG(ERROR) << "Inference error %d", status;
////    return status;
////  }
////  msOutputs = session->GetAllOutput();
//
//  ReadCalibData();
////  status = CompareOutput(msOutputs);
////  if (cleanData) {
////    for (auto &msOutput : msOutputs) {
////      for (auto &outputTensor : msOutput.second) {
////        delete outputTensor;
////      }
////    }
////    msOutputs.clear();
////  }
//  return 0;
//}
//
//int Benchmark::RunBenchmark(const std::string& deviceType) {
//  // Load graph
//  std::string modelName = _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1);
//
//  MS_LOG(INFO) << "start reading model file";
//  size_t size = 0;
//  char *graphBuf = ReadFile(_flags->modelPath.c_str(), &size);
//  if (graphBuf == nullptr) {
//    MS_LOG(ERROR) << "Load graph failed while running %s", modelName.c_str();
//    return 1;
//  }
//
//  if (deviceType == "NPU") {
//    session = mindspore::inference::CreateSession(graphBuf, size, mindspore::kAscendDevice, 0);
//  } else {
//    session = mindspore::inference::CreateSession(graphBuf, size, mindspore::kCPUDevice, 0);
//  }
//  if (session == nullptr) {
//    MS_LOG(ERROR) << "Create" << deviceType << " session return nullptr";
//  } else {
//    MS_LOG(INFO) << "Create" << deviceType << " session success";
//  }
//  //    session->RunGraph();
//  return 0;
//
////  auto startPrepareTime = GetTimeUs();
////  ctx = std::make_shared<Context>();
////  ctx->deviceCtx.type = type;
////  ctx->threadNum = _flags->numThreads;
////  ctx->cpuBindMode = static_cast<CpuBindMode>(_flags->cpuBindMode);
////  ConfigEnv(*ctx);
////
////  session = CreateSession(graphBuf, size, *ctx);
////  if (session == nullptr) {
////    MS_LOG(ERROR) << "new session failed while running %s", modelName.c_str();
////    return RET_ERROR;
////  }
////  auto endPrepareTime = GetTimeUs();
////#if defined(__arm__)
////  MS_LOG(INFO) << "PrepareTime = %lld ms, ", (endPrepareTime - startPrepareTime) / 1000;
////  printf("PrepareTime = %lld ms, ", (endPrepareTime - startPrepareTime) / 1000);
////#else
////  MS_LOG(INFO) << "PrepareTime = %ld ms, ", (endPrepareTime - startPrepareTime) / 1000;
////  printf("PrepareTime = %ld ms, ", (endPrepareTime - startPrepareTime) / 1000);
////#endif
////
////  // Load input
////  MS_LOG(INFO) << "start generate input data";
////  auto status = LoadInput();
////  if (status != 0) {
////    MS_LOG(ERROR) << "Generate input data error";
////    return status;
////  }
////  if (!_flags->resizeDims.empty()) {
////    auto startResizeTime = GetTimeUs();
////    auto status = session->Resize(msInputs);
////    auto endResizeTime = GetTimeUs();
////    if (status != 0) {
////      MS_LOG(ERROR) << "Resize session failed: %d", status;
////      return RET_ERROR;
////    } else {
////#if defined(__arm__)
////      MS_LOG(INFO) << "ResizeTime = %lld ms, ", (endResizeTime - startResizeTime) / 1000;
////#else
////      MS_LOG(INFO) << "ResizeTime = %ld ms, ", (endResizeTime - startResizeTime) / 1000;
////#endif
////    }
////  }
////
////  if (!_flags->calibDataPath.empty()) {
////    status = MarkAccuracy();
////    if (status != 0) {
////      MS_LOG(ERROR) << "Run MarkAccuracy error: %d", status;
////      return status;
////    }
////  } else {
////    status = MarkPerformance();
////    if (status != 0) {
////      MS_LOG(ERROR) << "Run MarkPerformance error: %d", status;
////      return status;
////    }
////  }
////
////  if (cleanData) {
////    for (auto &msInput : msInputs) {
////      delete msInput;
////    }
////    msInputs.clear();
////    for (auto &data : calibData) {
////      data.second->shape.clear();
////      data.second->data.clear();
////      delete data.second;
////    }
////    calibData.clear();
////  }
////
////  delete graphBuf;
////  ctx.reset();
////  session.reset();
////  return 0;
//}
//
//int Benchmark::Init() {
//  if (this->_flags == nullptr) {
//    return 1;
//  }
//  MS_LOG(INFO) << "ModelPath = " << this->_flags->modelPath;
//  MS_LOG(INFO) << "InDataPath = " << this->_flags->inDataPath;
//  MS_LOG(INFO) << "InDataType = " << this->_flags->inDataTypeIn;
//  MS_LOG(INFO) << "LoopCount = " << this->_flags->loopCount;
//  MS_LOG(INFO) << "DeviceType = " << this->_flags->device;
//  MS_LOG(INFO) << "AccuracyThreshold = " << this->_flags->accuracyThreshold;
//  MS_LOG(INFO) << "WarmUpLoopCount = " << this->_flags->warmUpLoopCount;
//  MS_LOG(INFO) << "NumThreads = " << this->_flags->numThreads;
//  MS_LOG(INFO) << "calibDataPath = " << this->_flags->calibDataPath;
//  if (this->_flags->cpuBindMode == -1) {
//    MS_LOG(INFO) << "cpuBindMode = MID_CPU";
//  } else if (this->_flags->cpuBindMode == 1) {
//    MS_LOG(INFO) << "cpuBindMode = HIGHER_CPU";
//  } else {
//    MS_LOG(INFO) << "cpuBindMode = NO_BIND";
//  }
//
//  this->_flags->inDataType = this->_flags->inDataTypeIn == "img" ? kImage : kBinary;
//
//  if (_flags->modelPath.empty()) {
//    MS_LOG(ERROR) << "modelPath is required";
//    return 1;
//  }
//  _flags->InitInputDataList();
//  _flags->InitResizeDimsList();
//  if (!_flags->resizeDims.empty() && _flags->resizeDims.size() != _flags->input_data_list.size()) {
//    MS_LOG(ERROR) << "Size of input resizeDims should be equal to size of input inDataPath";
//    return 1;
//  }
//
//  return 0;
//}

int RunBenchmark(int argc, const char **argv) {
  auto *graphBuf = new char[10];
  size_t size = 10;
  auto session = mindspore::inference::CreateSession(graphBuf, size, mindspore::kCPUDevice, 0);
  if (session == nullptr) {
    MS_LOG(ERROR) << "Create session return nullptr";
  } else {
    MS_LOG(INFO) << "Create session success";
  }
  return 0;
//  BenchmarkFlags flags;
//  Option<std::string> err = flags.ParseFlags(argc, argv);
//
//  if (err.IsSome()) {
//    std::cerr << err.Get() << std::endl;
//    std::cerr << flags.Usage() << std::endl;
//    return -1;
//  }
//
//  if (flags.help) {
//    std::cerr << flags.Usage() << std::endl;
//    return 0;
//  }
//
//  Benchmark mBenchmark(&flags);
//  auto status = mBenchmark.Init();
//  if (status != 0) {
//    MS_LOG(ERROR) << "Benchmark init Error : " << status;
//    return 1;
//  }
//
//  if (flags.device == "NPU") {
//    status = mBenchmark.RunBenchmark("NPU");
//  } else {
//    status = mBenchmark.RunBenchmark("CPU");
//  }
//
//  if (status != 0) {
//    MS_LOG(ERROR) << "Run Benchmark Error : " << status;
//    return 1;
//  }
//
//  MS_LOG(INFO) << "end of benchmark";
//  return 0;
}
}  // namespace minnie
}  // namespace mindspore
