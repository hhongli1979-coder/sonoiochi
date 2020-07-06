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

#include "mindspore/lite/include/model.h"
#include "src/fb_to_anf/minnie_build_graph.h"
#include "ir/func_graph.h"

namespace mindspore::lite {
Model *Model::Import(const char *model_buf, size_t size) {
#ifdef SUPPORT_TRAIN
  return dynamic_cast<Model *>(RunBuildAnfGraph(model_buf, size));
#else
  MS_EXCEPTION_IF_NULL(buf);
  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (!schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(ERROR) << "The buffer is invalid and fail to create graph.";
    return nullptr;
  }
  auto meta_graph = schema::GetMetaGraph(buf);
  return new Model(meta_graph);
#endif
}
}  // namespace mindspore::lite
