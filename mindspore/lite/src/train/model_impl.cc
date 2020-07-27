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

#include "src/train/model_impl.h"
#include <string>
#include <memory>
#include "src/common/anf_importer/import_from_meta_graphT.h"
#include "schema/model_generated.h"
#include "src/common/anf_importer/anf_importer.h"
#include "ir/func_graph.h"

namespace mindspore::lite {
std::shared_ptr<ModelImpl> ModelImpl::Import(const char *model_buf, size_t size) {
  MS_EXCEPTION_IF_NULL(model_buf);
  flatbuffers::Verifier verify((const uint8_t *)model_buf, size);
  if (!schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(ERROR) << "The buffer is invalid and fail to create graph.";
    return nullptr;
  }
  // todo hangangqiang remove when copy primitive done
  auto *inner_buf = new char[size];
  memcpy(inner_buf, model_buf, size);
  auto meta_graph = schema::GetMetaGraph(inner_buf);
  auto model = std::make_shared<ModelImpl>(meta_graph);
  auto ret = model->BuildOps();
  if (0 != ret) {
    MS_LOG(ERROR) << "BuildOps failed";
    return nullptr;
  }
  AnfImporter anfImporter(model);
  anfImporter.Import();
  return model;
//  MS_EXCEPTION_IF_NULL(meta_graph);
//  auto func_graph = std::make_shared<FuncGraph>();
//  auto importer = new AnfImporterFromMetaGraphT((schema::MetaGraphT *) meta_graph, model);
//  auto ret2 = importer->Import();
//  if (0 != ret2) {
//    MS_LOG(ERROR) << "Import anf_graph from meta_graphT failed, ret: " << ret;
//    return nullptr;
//  }
}

const lite::Primitive *ModelImpl::GetOp(const std::string &name) const {
  auto iter = ops.find(name);
  if (iter == ops.end()) {
    return nullptr;
  } else {
    return iter->second;
  }
}

void ModelImpl::FreeMetaGraph() { delete this->meta_graph; }

const schema::MetaGraph *ModelImpl::GetMetaGraph() const { return this->meta_graph; }

int ModelImpl::BuildOps() {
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
//        flatbuffers::FlatBufferBuilder fbb(1024);
//        schema::Conv2DBuilder conv2DBuilder(fbb);
//        conv2DBuilder.add_padMode(srcPrim->value_as_Conv2D()->padMode());
//        conv2DBuilder.add_channelOut(srcPrim->value_as_Conv2D()->channelOut());
//        conv2DBuilder.add_channelIn(srcPrim->value_as_Conv2D()->channelIn());
//        conv2DBuilder.add_strideH(srcPrim->value_as_Conv2D()->strideH());
//        conv2DBuilder.add_strideW(srcPrim->value_as_Conv2D()->strideW());
//        conv2DBuilder.add_dilateH(srcPrim->value_as_Conv2D()->dilateH());
//        conv2DBuilder.add_dilateW(srcPrim->value_as_Conv2D()->dilateW());
//        conv2DBuilder.add_kernelH(srcPrim->value_as_Conv2D()->kernelH());
//        conv2DBuilder.add_kernelW(srcPrim->value_as_Conv2D()->kernelW());
//        conv2DBuilder.add_padUp(srcPrim->value_as_Conv2D()->padUp());
//        conv2DBuilder.add_padDown(srcPrim->value_as_Conv2D()->padDown());
//        conv2DBuilder.add_padLeft(srcPrim->value_as_Conv2D()->padLeft());
//        conv2DBuilder.add_padRight(srcPrim->value_as_Conv2D()->padRight());
//        conv2DBuilder.add_format(srcPrim->value_as_Conv2D()->format());
//        conv2DBuilder.add_group(srcPrim->value_as_Conv2D()->group());
//        conv2DBuilder.add_activationType(srcPrim->value_as_Conv2D()->activationType());
//        schema::PrimitiveBuilder primBuilder(fbb);
//        primBuilder.add_value_type(srcPrim->value_type());
//        primBuilder.add_value(conv2DBuilder.Finish());
//
//        fbb.Finish(conv2DBuilder.Finish());
//        auto buf = fbb.GetBufferPointer();
//        auto conv2D = flatbuffers::GetRoot<schema::Conv2D>(buf);
//        fbb.Clear();
//
//        return const_cast<mindspore::predict::OpDef *>(opDef);
  }
}
}  // namespace mindspore::lite

