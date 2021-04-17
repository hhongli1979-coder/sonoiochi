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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_MANAGER_H_
#define MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_MANAGER_H_

#include "src/tensor.h"
#include "nnie_common.h"

namespace mindspore::lite {
class NNIEManager {
 public:
  static NNIEManager *GetInstance() {
    static NNIEManager manager;
    return &manager;
  }

  NNIEManager() {}

  ~NNIEManager() {}

  int Init(char *model_buf, int size);

  int FillData(std::vector<lite::Tensor *> inputs, unsigned int seg_id);

  int Run(std::vector<lite::Tensor *> outputs, unsigned int seg_id);

  void Release();

 private:
  int GetOutputData(std::vector<lite::Tensor *> outputs);

  char *wk_model_ = nullptr;

  int model_size_ = 0;

  NnieRunCfg nnie_cfg_;
};

}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_AGENT_NNIE_NNIE_MANAGER_H_
