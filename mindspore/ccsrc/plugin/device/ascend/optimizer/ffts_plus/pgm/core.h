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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_CORE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_CORE_H_

#include <cstdint>
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>

#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"

namespace mindspore::opt::pgm {

using DataTypeSize = size_t;
using Time = size_t;
using PeId = size_t;

class Todo {};
class Context {};
enum OptimizationLevel { O_0, O_1, O_2, O_3 };
enum MemType { CacheL2, GlobalMem };
enum CoreType { None, AIC, AIV, AICPU, MIXAIC, MIXAIV, SDMA, NOTIFY, WRITEVALUE };
CoreType StringToCoreType(const std::string &core_type);

using Policy = FFTSNodeInfo;

struct Tensor {
  size_t id;  // TODO(samuelbt) unique id
  TypeId type_id;
  std::vector<int64_t> shape;
  // std::vector<string> dimension; //TODO(samuelbt) what is dimension
  DataTypeSize dtype_size;
  int64_t GetMemSize();
};

struct Config {
  OptimizationLevel level;
  bool multi;
  std::string optimizer;

  static Config GetConfig(const Context &context);
};

class PEL {};
class Bandwidth {};
class PeakPerformance {};

// TODO(samuelbt): review this class
class Roofline {
  std::unordered_map<MemType, Bandwidth> memories_;
  std::unordered_map<CoreType, PeakPerformance> peak_performance_;

 public:
  Todo GetRooflineValue(float operational_intensity);
};

class FFTSAbstractModel {
  using Pem = std::unordered_map<CoreType, int32_t>;
  using Mem = std::unordered_map<MemType, int32_t>;

 public:
  const Pem &pem() const { return this->pem_; }
  const Mem &mem() const { return this->mem_; }

 private:
  Pem pem_;
  Mem mem_;
  uint32_t ffts_context_size_;
  std::shared_ptr<Roofline> roofline_;
};

template <typename Out, typename... Args>
class Algorithm {
 public:
  using Output = Out;

  Algorithm() = default;
  virtual ~Algorithm() = default;
  virtual Output Process(Args... args) = 0;
  Output operator()(Args... args) { return this->Process(args...); }
};

template <typename Out>
class Algorithm<Out> {
 public:
  using Output = Out;
  virtual ~Algorithm() = default;

  virtual Output Process() = 0;
  Output operator()() { this->Process(); }
};

}  // namespace mindspore::opt::pgm
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_PLUS_PGM_CORE_H_
