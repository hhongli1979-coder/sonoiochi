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

#include "src/train/train_export.h"
#include <utility>
#include <memory>
#include <vector>
#include <map>
#include "src/train/train_utils.h"

namespace mindspore {
namespace lite {

schema::TensorT *TrainExport::CreateTensor(const mindspore::lite::Tensor *tensor) {
  auto tensorT = std::make_unique<schema::TensorT>();
  tensorT->dataType = tensor->data_type();
  tensorT->dims = tensor->shape();
  tensorT->format = tensor->format();
  tensorT->name = tensor->tensor_name();
  tensorT->refCount = 0;
  tensorT->offset = 0;
  for (auto quant_param : tensor->quant_params()) {
    auto quantParamT = std::make_unique<schema::QuantParamT>();
    quantParamT->scale = quant_param.scale;
    quantParamT->zeroPoint = quant_param.zeroPoint;
    quantParamT->min = 0;
    quantParamT->max = 0;
    quantParamT->narrowRange = true;
    quantParamT->numBits - quant_param.bitNum;
    quantParamT->inited = quant_param.inited;
    quantParamT->varCorr = quant_param.var_corr;
    quantParamT->meanCorr = quant_param.mean_corr;
    quantParamT->dstDtype = quant_param.dstDtype;
    quantParamT->roundType = quant_param.roundType;
    quantParamT->multiplier = quant_param.multiplier;
    tensorT->quantParams.emplace_back(std::move(quantParamT));
  }
  tensorT->quantClusters = tensor->quant_clusters();
  return tensorT.release();
}

mindspore::lite::Model::Node *TrainExport::FindNode(const mindspore::kernel::LiteKernel *kernel) {
  auto nodes = model_->all_nodes_;
  auto it = std::find_if(nodes.begin(), nodes.end(),
                         [&kernel](mindspore::lite::Model::Node *n) { return (kernel->name() == n->name_); });
  return *it;
}

schema::CNodeT *TrainExport::CreateCNode(const mindspore::kernel::LiteKernel *kernel, std::vector<uint32_t> inputIndex,
                                         std::vector<uint32_t> outputIndex) {
  auto cnodeT = std::make_unique<schema::CNodeT>();
  cnodeT->inputIndex = inputIndex;
  cnodeT->outputIndex = outputIndex;
  cnodeT->name = kernel->name();
  // cnodeT->quantType = kernel->;
  auto primitiveT = std::make_unique<schema::PrimitiveT>();
  // find kernel in model
  auto *node = FindNode(kernel);
  auto primitive = reinterpret_cast<schema::Primitive *>(const_cast<void *>(node->primitive_));
  primitiveT->value.type = primitive->value_type();
  primitiveT->value.value = primitive->mutable_value();
  return cnodeT.release();
}

schema::MetaGraphT *TrainExport::Export(const std::vector<mindspore::kernel::LiteKernel *> &kernels,
                                        const std::vector<mindspore::lite::Tensor *> &tensors) {
  std::map<int, int> remap;
  std::vector<int> map_index;
  int tensor_idx = 0;
  auto meta_graph = std::make_unique<schema::MetaGraphT>();
  meta_graph->fmkType = 0;
  meta_graph->name = model_->name_;
  meta_graph->version = model_->version_;
  for (const auto kernel : kernels) {
    std::vector<uint32_t> in_idx, out_idx;
    for (const auto tensor : kernel->in_tensors()) {
      int id = TSFindTensor(tensors, tensor);
      auto it = remap.find(id);
      if (it == remap.end()) {
        remap[id] = tensor_idx;
        in_idx.push_back(tensor_idx);
        map_index.push_back(id);
        tensor_idx++;
      } else {
        in_idx.push_back(it->second);
      }
    }
    for (const auto tensor : kernel->out_tensors()) {
      int id = TSFindTensor(tensors, tensor);
      auto it = remap.find(id);
      if (it == remap.end()) {
        remap[id] = tensor_idx;
        map_index.push_back(id);
        out_idx.push_back(tensor_idx);
        tensor_idx++;
      } else {
        out_idx.push_back(it->second);
      }
    }
    auto cnode = CreateCNode(kernel, in_idx, out_idx);
    meta_graph->nodes.emplace_back(cnode);
  }
  for (auto id : map_index) {
    mindspore::lite::Tensor *tensor = tensors.at(id);
    auto tensorT = CreateTensor(tensor);
    meta_graph->allTensors.emplace_back(tensorT);
  }
  return meta_graph.release();
}

schema::MetaGraphT *TrainExport::ExportFwd(const TrainSession *session) {
  model_ = session->model();
  // copy and optimize model here **
  const auto fwd_kernels = session->inference_kernels();
  auto tensors = session->tensors();
  return Export(fwd_kernels, tensors);
}

}  // namespace lite
}  // namespace mindspore
