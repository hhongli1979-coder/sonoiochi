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
#ifndef MINDSPORE_INCLUDE_API_MODEL_H
#define MINDSPORE_INCLUDE_API_MODEL_H

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <utility>
#include "include/api/status.h"
#include "include/api/types.h"
#include "include/api/graph.h"
#include "include/api/cell.h"

namespace mindspore {
class ModelImpl;

class MS_API Model {
 public:
  struct Context;

  explicit Model(const std::vector<Output> &network, const std::shared_ptr<Context> &model_context);
  explicit Model(const GraphCell &graph, const std::shared_ptr<Context> &model_context);
  ~Model();
  Model(const Model &) = delete;
  void operator=(const Model &) = delete;

  Status Build();
  Status Resize(const std::vector<MSTensor> &inputs, const std::vector<std::vector<int64_t>> &dims);

  Status Predict(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs);

  std::vector<MSTensor> GetInputs();
  std::vector<MSTensor> GetOutputs();

  static bool CheckModelSupport(const std::string &device_type, ModelType model_type);

 private:
  std::shared_ptr<ModelImpl> impl_;
};

struct Model::Context {
  virtual ~Context() = default;
};

struct LiteContext : public Model::Context {
  enum DeviceType : uint32_t {
    DI_CPU = 0,
    DI_GPU = 1,
    DI_NPU = 2,
  };

  /// \brief CpuDeviceInfo defined for CPU's configuration information.
  struct CpuDeviceInfo {
    enum CpuBindMode : uint32_t {
      NO_NIND = 0,
      HIGHER_CPU = 1,
      MID_CPU = 2,
    };

    bool enable_float16 = false; /**< prior enable float16 inference */
    CpuBindMode cpu_bind_mode = MID_CPU;
  };

  /// \brief GpuDeviceInfo defined for GPU's configuration information.
  struct GpuDeviceInfo {
    bool enable_float16 = false; /**< prior enable float16 inference */
  };

  /// \brief NpuDeviceInfo defined for NPU's configuration information.
  struct NpuDeviceInfo {
    int frequency = 3; /**< npu frequency inference */
  };

  /// \brief DeviceInfo defined for backend's configuration information.
  union DeviceInfo {
    CpuDeviceInfo cpu_device_info;
    GpuDeviceInfo gpu_device_info;
    NpuDeviceInfo npu_device_info;
    uint8_t reserve[1000];
  };

  std::string vendor_name;
  int32_t thread_num = 2;
  int32_t allocator_id = -1;
  std::vector<std::pair<enum DeviceType, DeviceInfo>> context_list;
  uint8_t reserve[1000];
};

struct AscendContext : public Model::Context {
  std::string insert_op_config_path;
  std::string input_format;
  std::string output_type;
  std::string precision_mode;
  std::string op_select_impl_mode;
  uint8_t reserve[1000];
};
}  // namespace mindspore
#endif  // MINDSPORE_INCLUDE_API_MODEL_H
