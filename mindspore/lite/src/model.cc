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

#include "include/model.h"
#include "schema/model_generated.h"
#include "src/load_anf/load_anf.h"
#include "ir/func_graph.h"

namespace mindspore::lite {
#ifdef SUPPORT_TRAIN
std::shared_ptr<Model> Model::Import(const char *model_buf, size_t size) {
  MS_EXCEPTION_IF_NULL(model_buf);
  flatbuffers::Verifier verify((const uint8_t *)model_buf, size);
  if (!schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(ERROR) << "The buffer is invalid and fail to create graph.";
    return nullptr;
  }
  auto meta_graph = schema::GetMetaGraph(model_buf);
  auto model = std::make_shared<Model>(meta_graph);
  auto ret = model->BuildOps();
  if (0 != ret) {
    MS_LOG(ERROR) << "BuildOps failed";
    return nullptr;
  }
  AnfImporter anfImporter(model.get());
  anfImporter.Import();
  return model;
}
#else
std::shared_ptr<Model> Model::Import(const char *model_buf, size_t size) {
  MS_EXCEPTION_IF_NULL(model_buf);
  flatbuffers::Verifier verify((const uint8_t *)model_buf, size);
  if (!schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(ERROR) << "The buffer is invalid and fail to create graph.";
    return nullptr;
  }
  auto meta_graph = schema::GetMetaGraph(model_buf);
  auto model = std::make_shared<Model>(meta_graph);
  auto ret = model->BuildOps();
  if (0 != ret) {
    MS_LOG(ERROR) << "BuildOps failed";
    return nullptr;
  }
  return model;
}
#endif

const lite::Primitive *Model::GetOp(const std::string &name) const {
  auto iter = ops.find(name);
  if (iter == ops.end()) {
    return nullptr;
  } else {
    return iter->second;
  }
}

void Model::FreeGraph() {
  delete this->meta_graph;
}

const schema::MetaGraph *Model::GetMetaGraph() const { return this->meta_graph; }

int Model::BuildOps() {
  if (this->meta_graph == nullptr) {
    MS_LOG(ERROR) << "mete_graph is nullptr";
    return -1;
  }
  for (size_t i = 0; i < meta_graph->nodes()->size(); i++) {
    auto cNode = meta_graph->nodes()->GetAs<schema::CNode>(i);
    auto name = cNode->name()->str();
    auto srcPrim = cNode->primitive();
    if (srcPrim->value_type() != schema::PrimitiveType_Conv2D) {
      continue;
    }
    // todo hangangqiang copy primitive
    this->ops[name] = new lite::Conv2D(const_cast<schema::Primitive *>(srcPrim));
    return 0;
//    flatbuffers::FlatBufferBuilder fbb(1024);
//    schema::Conv2DBuilder conv2DBuilder(fbb);
//    conv2DBuilder.add_padMode(srcPrim->value_as_Conv2D()->padMode());
//    conv2DBuilder.add_channelOut(srcPrim->value_as_Conv2D()->channelOut());
//    conv2DBuilder.add_channelIn(srcPrim->value_as_Conv2D()->channelIn());
//    conv2DBuilder.add_strideH(srcPrim->value_as_Conv2D()->strideH());
//    conv2DBuilder.add_strideW(srcPrim->value_as_Conv2D()->strideW());
//    conv2DBuilder.add_dilateH(srcPrim->value_as_Conv2D()->dilateH());
//    conv2DBuilder.add_dilateW(srcPrim->value_as_Conv2D()->dilateW());
//    conv2DBuilder.add_kernelH(srcPrim->value_as_Conv2D()->kernelH());
//    conv2DBuilder.add_kernelW(srcPrim->value_as_Conv2D()->kernelW());
//    conv2DBuilder.add_padUp(srcPrim->value_as_Conv2D()->padUp());
//    conv2DBuilder.add_padDown(srcPrim->value_as_Conv2D()->padDown());
//    conv2DBuilder.add_padLeft(srcPrim->value_as_Conv2D()->padLeft());
//    conv2DBuilder.add_padRight(srcPrim->value_as_Conv2D()->padRight());
//    conv2DBuilder.add_format(srcPrim->value_as_Conv2D()->format());
//    conv2DBuilder.add_group(srcPrim->value_as_Conv2D()->group());
//    conv2DBuilder.add_activationType(srcPrim->value_as_Conv2D()->activationType());
//    schema::PrimitiveBuilder primBuilder(fbb);
//    primBuilder.add_value_type(srcPrim->value_type());
//    primBuilder.add_value(conv2DBuilder.Finish());
//
//    fbb.Finish(conv2DBuilder.Finish());
//    auto buf = fbb.GetBufferPointer();
//    auto conv2D = flatbuffers::GetRoot<schema::Conv2D>(buf);
//    fbb.Clear();
//
//    return const_cast<mindspore::predict::OpDef *>(opDef);
  }
}
}  // namespace mindspore::lite
