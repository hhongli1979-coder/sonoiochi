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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_AI_CORE_EXECUTOR_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_AI_CORE_EXECUTOR_H_

#include "runtime/device/executor/executor.h"

namespace mindspore {
namespace device {
namespace ascend {
struct TilingData {
  void *tiling_data;
  size_t tiling_size;
};
class AiCoreExecutor : public Executor {
 public:
  AiCoreExecutor(const void *stub_fubc, uint32_t block_dim, void *args, uint32_t arg_size, void *tiling_data, uint32_t op_para_size, void *stream)
    : Executor(stream),
      stub_func_(stub_fubc),
      block_dim_(block_dim),
      args_(args),
      arg_size_(arg_size),
      tiling_data_(tiling_data),
      op_para_size_(op_para_size) {}
  ~AiCoreExecutor() override;

  bool Execute() override;
  bool InferShape() override;
  bool UpdateArgs() override;
  bool IsDynamicShape() override;

 private:
  const void *stub_func_;
  uint32_t block_dim_;
  void *args_;
  uint32_t arg_size_;
  void *tiling_data_;
  uint32_t op_para_size_;

  bool ComputeTiling();
  bool CopyTilingToDevice();
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_AI_CORE_EXECUTOR_H_
