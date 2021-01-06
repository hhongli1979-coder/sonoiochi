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

#ifndef MINDSPORE_CCSRC_CXX_API_GRAPH_MS_GPU_TRT_LOGGER_H

#include <utility>
#include <map>
#include <string>
#include <NvInfer.h>
#include "utils/log_adapter.h"

namespace mindspore::api::trt {
class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char *msg) override {
#ifdef USE_GLOG
    static std::map<Severity, std::pair<int, std::string>> logger_map = {
      {Severity::kVERBOSE, {google::GLOG_INFO, "VERBOSE"}},
      {Severity::kINFO, {google::GLOG_INFO, "INFO"}},
      {Severity::kWARNING, {google::GLOG_WARNING, "WARNING"}},
      {Severity::kERROR, {google::GLOG_ERROR, "ERROR"}},
      {Severity::kINTERNAL_ERROR, {google::GLOG_ERROR, "INTERNAL ERROR"}}};

    auto level = logger_map[severity];
    google::LogMessage("", 0, level.first).stream() << "[TensorRT " << level.second << "]" << msg << std::endl;
#endif  // USE_GLOG
  }
};
}  // namespace mindspore::api::trt

#endif  // MINDSPORE_CCSRC_CXX_API_GRAPH_MS_GPU_TRT_LOGGER_H
