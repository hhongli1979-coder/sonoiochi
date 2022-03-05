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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_FFTS_KNOWLEDGE_LIB_MANAGER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_FFTS_KNOWLEDGE_LIB_MANAGER_H_
#include <vector>
#include <string>
#include <utility>
#include <nlohmann/json.hpp>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "plugin/device/ascend/optimizer/ffts/ffts_knowledge_lib.h"

namespace mindspore {
namespace opt {
class FFTSKnowledgeLibManager {
 public:
  static FFTSKnowledgeLibManager &Instance();

  void Load();

  bool Query(size_t graph_id, FFTSKnowledgeLibPtr *knowledge_lib);

 private:
  FFTSKnowledgeLibManager() = default;
  ~FFTSKnowledgeLibManager() = default;
  DISABLE_COPY_AND_ASSIGN(FFTSKnowledgeLibManager);

  HashMap<size_t, FFTSKnowledgeLibPtr> knowledge_lib_map_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTS_FFTS_KNOWLEDGE_LIB_MANAGER_H_