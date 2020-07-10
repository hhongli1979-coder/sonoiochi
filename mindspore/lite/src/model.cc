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

#ifdef SUPPORT_TRAIN
#include "src/train/model_impl.h"
using ModelImpl = mindspore::lite::train::ModelImpl;
#else
#include "src/model_impl.h"
#endif
#include "include/model.h"

namespace mindspore::lite {
Model::Model() { modelImpl = new ModelImpl(); }

Model::Model(const schema::MetaGraph *graph) { this->modelImpl = new ModelImpl(graph); }

std::shared_ptr<Model> Model::Import(const char *model_buf, size_t size) {
  auto model = std::make_shared<Model>();
  model->modelImpl = ModelImpl::Import(model_buf, size);
  return model;
}

const lite::Primitive *Model::GetOp(const std::string &name) const { return modelImpl->GetOp(name); }

void Model::FreeMetaGraph() { return modelImpl->FreeMetaGraph(); }

const schema::MetaGraph *Model::GetMetaGraph() const { return modelImpl->GetMetaGraph(); }

int Model::BuildOps() { return modelImpl->BuildOps(); }
}  // namespace mindspore::lite
