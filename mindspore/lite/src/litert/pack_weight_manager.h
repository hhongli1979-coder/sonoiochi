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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_PACK_WEIGHT_MANAGER_H_
#define MINDSPORE_LITE_SRC_RUNTIME_PACK_WEIGHT_MANAGER_H_
#include <memory>
#include <vector>
#include "include/model.h"
#include "include/errorcode.h"
#include "src/tensor.h"
#ifdef SHARING_MODEL_WEIGHT
#include "src/litert/pack_weight.h"
#endif
namespace mindspore::lite {

struct NumaFbModelBuf {
  void *fb_model_buf = nullptr;
  size_t buf_size = 0;
  int numa_id = -1;
};

class PackWeightManager {
 public:
  static PackWeightManager *GetInstance();
  ~PackWeightManager() = default;
  STATUS InitPackWeightManagerByBuf(const char *model_buf, size_t model_size, int numa_id);
  char *GetSharedModelBuf(const char *model_buf, int numa_id);
  STATUS StoreOriginTensorData(Model *model, std::vector<Tensor *> *all_tensors);
  void *GetPackData(const void *tensor_data, const size_t size, bool *is_packed);
  void Free(void *tensor_data);
  bool IsCopyTensor(int op_type);
  void *ReplaceFp16Data(void *origin_fp16_data, size_t size, bool *replace);
  void FreePackWeight(std::vector<char *> model_bufs);
  void DeleteOriginModelBufInfo(const char *model_buf);
  size_t GetRunnerID();
  void *GetFbModelBuf(size_t *data_size, bool *is_shared_fb_buf,
                      std::map<std::string, std::map<std::string, std::string>> config_info);
  STATUS StoreFbModelBuf(void *model_buf, size_t *data_size,
                         std::map<std::string, std::map<std::string, std::string>> config_info);
  void ReleaseRunnerBuf(size_t runner_id);

 private:
  void *MallocData(size_t size);
  void FreeData(void *tensor_data);
  PackWeightManager() = default;
  bool is_parallel_ = false;
#ifdef SHARING_MODEL_WEIGHT
  std::shared_ptr<PackWeight> pack_weight_ = nullptr;
#endif
  std::map<std::string, NumaFbModelBuf> shared_runner_buf_;
  std::vector<size_t> runner_ids_;
  size_t runner_id_ = 0;
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_PACK_WEIGHT_MANAGER_H_
