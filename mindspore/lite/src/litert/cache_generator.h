/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
 * limitations under the cense.
 */

#ifndef MINDSPORE_LITE_SRC_LITERT_CACHE_GENERATOR_H_
#define MINDSPORE_LITE_SRC_LITERT_CACHE_GENERATOR_H_

#include <map>
#include <string>
#include <vector>
#include "src/executor/kernel_exec.h"
#include "src/tensor.h"
#include "include/model.h"

namespace mindspore {
namespace cache {
struct CacheT;
}
}  // namespace mindspore
namespace mindspore {
namespace lite {
namespace cache {
class CacheGenerator {
 public:
  CacheGenerator() = default;
  virtual ~CacheGenerator();
  int Init();
  int CacheGraphProperty(bool train_model, bool control_flow_model, bool infer_shape_done, bool infer_along_running);
  int CacheGraphStructure(const Model *model, const std::vector<Tensor *> &tensors,
                          const std::vector<kernel::KernelExec *> &kernels);
  int CacheDataInKernel(const kernel::Kernel *kernel, int key, void *data, size_t length);
  int CacheFinish(const std::string &file_path);

 private:
  bool CheckCanCache(const Model *model, const std::vector<kernel::KernelExec *> &kernels);
  bool IsNeedCacheTensorData(schema::Tensor *origin, Tensor *tensor);
  int CacheTensor(const Model *model, const std::vector<Tensor *> &tensors);
  int CacheKernel(const std::vector<kernel::KernelExec *> &kernels,
                  const std::map<kernel::KernelExec *, int> &kernel_map, const std::map<Tensor *, int> &tensor_map);
  int CacheSubGraph(const std::vector<kernel::KernelExec *> &kernels, const std::map<kernel::KernelExec *, int> &kernel_map, const std::map<Tensor *, int> &tensor_map);
  mindspore::cache::CacheT *cache_container_{nullptr};
  std::map<const kernel::Kernel *, int> kernel_map_;
};
}  // namespace cache
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_LITERT_CACHE_GENERATOR_H_
