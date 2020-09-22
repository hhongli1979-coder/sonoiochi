/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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
#include <string>

#include "pipeline/jit/gpipe_split.h"
#include "pipeline/jit/gpipe/gpipe_transformer.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "ir/tensor.h"
#include "ir/manager.h"
#include "frontend/optimizer/cse.h"
#include "utils/log_adapter.h"
#include "utils/convert_utils.h"

namespace mindspore {
namespace pipeline {

bool TransformOps(const ResourcePtr &res) {
  // TODO(panyifeng): Get stage id from context
  int stage = 0;
  auto manager = res->manager();
  auto transformer = std::make_shared<GpipeTransformer>(manager, stage);
  // Do graph coloring
  transformer->Coloring();
  // Do color broadcasting
  transformer->BroadCastColoring();
  // Cut borders with send/receive operator
  transformer->CutBorders();

  return true;
}
}  // namespace pipeline
}  // namespace mindspore
