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

#include "src/ops/splice.h"
#include <vector>
#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE

std::vector<int> Splice::GetContext() const { return this->primitive_->value.AsSplice()->context; }

std::vector<int> Splice::GetForwardIndexes() const { return this->primitive_->value.AsSplice()->forward_indexes; }

int Splice::GetOutputDim() const { return this->primitive_->value.AsSplice()->output_dim; }

#else
int Splice::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto attr = primitive->value_as_Splice();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "value_as_Splice return nullptr";
    return RET_ERROR;
  }
  std::vector<int> context;
  if (attr->context() != nullptr) {
    auto fb_ctx = attr->context();
    for (int i = 0; i < static_cast<int>(fb_ctx->size()); i++) {
      context.push_back(fb_ctx->data()[i]);
    }
  }
  std::vector<int> forward_indexes;
  if (attr->forward_indexes() != nullptr) {
    auto fb_f_i = attr->forward_indexes();
    for (int i = 0; i < static_cast<int>(fb_f_i->size()); i++) {
      forward_indexes.push_back(fb_f_i->data()[i]);
    }
  }
  auto val_offset = schema::CreateSpliceDirect(*fbb, &context, &forward_indexes, attr->output_dim());
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_Splice, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}

std::vector<int> Splice::GetContext() const {
  auto context = this->primitive_->value_as_Splice()->context();
  return std::vector<int>(context->begin(), context->end());
}

std::vector<int> Splice::GetForwardIndexes() const {
  auto fi = this->primitive_->value_as_Splice()->forward_indexes();
  return std::vector<int>(fi->begin(), fi->end());
}

int Splice::GetOutputDim() const { return this->primitive_->value_as_Splice()->output_dim(); }

PrimitiveC *SpliceCreator(const schema::Primitive *primitive) { return PrimitiveC::NewPrimitiveC<Splice>(primitive); }

Registry SpliceRegistry(schema::PrimitiveType_Splice, SpliceCreator);

#endif

int Splice::InferShape(std::vector<Tensor *> inputs_, std::vector<Tensor *> outputs_) {
  if (inputs_.size() != 1) {
    MS_LOG(ERROR) << "Splice should have one input";
    return RET_ERROR;
  }
  if (outputs_.size() != 1) {
    MS_LOG(ERROR) << "Splice should have one output";
    return RET_ERROR;
  }
  Tensor *input = inputs_.at(0);
  Tensor *output = outputs_.at(0);
  std::vector<int> in_shape = input->shape();
  int context_size = GetContext().size();
  int out_dim = GetOutputDim();
  output->set_data_type(input->data_type());
  output->set_format(input->format());
  std::vector<int> out_shape(in_shape);
  out_shape.at(1) = in_shape.at(1) - context_size + 1;
  out_shape.at(2) = out_dim;
  output->set_shape(out_shape);
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
