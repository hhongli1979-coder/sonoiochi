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

#include "ps/server/model_storage.h"
#include "ps/server/train_engine.h"

namespace mindspore {
namespace ps {
void ModelStorage::Init() {
  if (!TrainEngine::GetInstance().IsInited()) {
    MS_LOG(EXCEPTION) << "Train engine must be initialized before model storage.";
    return;
  }

  iter_to_model_[0] = GenNewModelMem();
  model_max_cnt_ = 3;
}

}  // namespace ps
}  // namespace mindspore