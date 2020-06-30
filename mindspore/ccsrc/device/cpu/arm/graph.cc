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

#include "device/cpu/arm/graph.h"
#include "utils/log_adapter.h"
#include "device/cpu/arm/op_factory.h"

using mindspore::kernel::LiteKernelMod;

namespace mindspore::device {
Graph::Graph() = default;

Graph::~Graph() = default;

std::vector<OrderedKernels *> Graph::GetSubgraphs() const { return this->subGraphs; }

Graph *Graph::CreateGraph(const uint8_t *buf, size_t size, Context *context) {
  if (buf == nullptr) {
    MS_LOG(ERROR) << "The input buffer is nullptr.";
    return nullptr;
  }

  flatbuffers::Verifier verifier((const uint8_t *)(buf), size);
  if (!lite::VerifyGraphDefBuffer(verifier)) {
    MS_LOG(ERROR) << "The input buffer is not a valid flatbuffer.";
    return nullptr;
  }

  auto graphDef = lite::GetGraphDef(buf);
  auto graph = std::make_unique<Graph>();
  auto ret = graph->Build(graphDef, context);
  if (0 != ret) {
    MS_LOG(ERROR) << "Build Graph failed.";
    return nullptr;
  }
  return graph.release();
}

int Graph::Build(const lite::GraphDef *graphDef, Context *context) {
  if (graphDef == nullptr) {
    MS_LOG(ERROR) << "The input graphDef is nullptr.";
    return -1;
  }

  for (size_t i = 0; i < graphDef->subgraphs()->size(); i++) {
    auto *subGraph = OrderedKernels::CreateFromSubGraphDef(graphDef->subgraphs()->GetAs<lite::SubGraphDef>(i), context);
    if (nullptr == subGraph) {
      MS_LOG(ERROR) << "CreateFromSubGraphDef return nullptr";
      return -1;
    }
    this->subGraphs.emplace_back(subGraph);
  }
  // free graphbuf ?
  return 0;
}

OrderedKernels::OrderedKernels() = default;

OrderedKernels::~OrderedKernels() = default;
//
//OrderedKernels *OrderedKernels::CreateFromBuf(const uint8_t *buf, size_t size, Context *context) {
//  if (buf == nullptr) {
//    MS_LOG(ERROR) << "The input buffer is nullptr.";
//    return nullptr;
//  }
//
//  flatbuffers::Verifier verifier((const uint8_t *)(buf), size);
//  if (!lite::VerifyGraphDefBuffer(verifier)) {
//    MS_LOG(ERROR) << "The input buffer is not a valid flatbuffer.";
//    return nullptr;
//  }
//
//  auto *graphDef = lite::GetGraphDef(buf);
//  auto graph = std::make_unique<Graph>();
//
//  auto *subGraphDef = graphDef->subgraphs()->GetAs<lite::SubGraphDefT>(0);
//  auto ret = graph->Build(graphDef, context);
//  if (0 != ret) {
//    MS_LOG(ERROR) << "Build Graph failed.";
//    return nullptr;
//  }
//  return graph.release();
//}

OrderedKernels *OrderedKernels::CreateFromSubGraphDef(const lite::SubGraphDef *subGraphDef, Context *context) {
  if (subGraphDef == nullptr) {
    MS_LOG(ERROR) << "The input subGraphDef is nullptr.";
    return nullptr;
  }
  auto subGraph = std::make_unique<OrderedKernels>();
  auto ret = subGraph->Build(subGraphDef, context);
  if (0 != ret) {
    MS_LOG(ERROR) << "Build SubGraph failed.";
    return nullptr;
  }
  return subGraph.release();
}

std::vector<LiteKernelMod *> OrderedKernels::GetKernels() const { return this->kernels; }

int OrderedKernels::Build(const lite::SubGraphDef *subGraphDef, Context *context) {
  if (subGraphDef == nullptr) {
    MS_LOG(ERROR) << "The input subGraphDef is nullptr.";
    return -1;
  }

  auto ret = ConvertTensors(subGraphDef);
  if (0 != ret) {
    MS_LOG(ERROR) << "ConvertTensors failed: " << ret;
    return ret;
  }

  ret = ConvertKernels(subGraphDef, context);
  if (0 != ret) {
    MS_LOG(ERROR) << "ConvertKernels failed: " << ret;
    return ret;
  }

  ret = InitGraphInOutTensor(subGraphDef);
  if (0 != ret) {
    MS_LOG(ERROR) << "InitGraphInOutTensor failed: " << ret;
    return ret;
  }

  ret = SortKernels();
  if (0 != ret) {
    MS_LOG(ERROR) << "SortKernels failed: " << ret;
    return ret;
  }
  return 0;
}

template <typename T>
bool IsContain(const std::vector<T> &vec, T element) {
  for (auto iter = vec.begin(); iter != vec.end(); iter++) {
    if (*iter == element) {
      return true;
    }
  }
  return false;
}

int OrderedKernels::ConvertTensors(const lite::SubGraphDef *subGraphDef) {
  uint32_t tensorCount = subGraphDef->allTensors()->size();
  for (uint32_t i = 0; i < tensorCount; i++) {
    auto *tensorDef = subGraphDef->allTensors()->GetAs<lite::TensorDef>(i);
    if (tensorDef == nullptr) {
      MS_LOG(ERROR) << i << "th tensorDef in subGraphDef is nullptr";
      return -1;
    }
    std::vector<int> shape;
    if (tensorDef->dims() == nullptr) {
      MS_LOG(DEBUG) << "Dims of " << i << "th tensorDef is nullptr";
    } else {
      if (tensorDef->refCount() == lite::MSCONST_WEIGHT_REFCOUNT) {
        for (size_t j = 0; j < tensorDef->dims()->size(); j++) {
          shape.push_back(tensorDef->dims()->data()[j]);
        }
      }
    }
    int dataType = tensorDef->dataType();
    auto *tensor = new tensor::Tensor(TypeId(dataType), shape, tensorDef->refCount() == lite::MSCONST_WEIGHT_REFCOUNT);
    if (tensorDef->refCount() == lite::MSCONST_WEIGHT_REFCOUNT && tensorDef->data() != nullptr &&
        tensorDef->data()->size() > 0) {
      if (shape.empty()) {
        shape.push_back(1);
      }
      MS_ASSERT(data != nullptr);
      MS_ASSERT(tensor->Size() == tensorDef->data()->size());
      // no copy data, do copy when call LiteKernel::Init
      tensor->SetData(const_cast<unsigned char *>(tensorDef->data()->data()));
    }
    this->tensors.emplace_back(tensor);
  }
  return 0;
}

int OrderedKernels::ConvertKernels(const lite::SubGraphDef *subGraphDef, Context *context) {
  uint32_t kernelCount = subGraphDef->nodes()->size();
  for (uint32_t i = 0; i < kernelCount; i++) {
    auto opDef = subGraphDef->nodes()->GetAs<lite::OpDef>(i);
    std::vector<tensor::Tensor *> inputs;
    std::vector<tensor::Tensor *> outputs;
    auto inIndexes = opDef->inputIndex();
    for (size_t j = 0; j < inIndexes->size(); j++) {
      inputs.emplace_back(this->tensors.at(size_t(inIndexes->GetAs<uint32_t>(j))));
    }
    auto outIndexes = opDef->outputIndex();
    for (size_t j = 0; j < outIndexes->size(); j++) {
      outputs.emplace_back(this->tensors.at(size_t(outIndexes->GetAs<uint32_t>(j))));
    }
    auto *kernel = OpFactory::GetInstance()->GetOp(inputs, outputs, *opDef, context);
    if (nullptr == kernel) {
      MS_LOG(ERROR) << "Create kernel return nullptr, name: " << opDef->name()->str()
                    << ", type: " << lite::EnumNameOpT(opDef->attr_type());
      return -1;
    }
    kernels.emplace_back(kernel);
  }
  return 0;
}

int OrderedKernels::InitGraphInOutTensor(const lite::SubGraphDef *subGraphDef) {
  for (size_t i = 0; i < subGraphDef->inputIndex()->size(); i++) {
    auto index = size_t(subGraphDef->inputIndex()->GetAs<uint32_t>(i));
    MS_ASSERT(tensors.size() > index);
    auto *tensor = tensors.at(index);
    MS_ASSERT(nullptr != tensor);
    tensor->MallocData();
    auto ret = tensor->MallocData();
    if (0 != ret) {
      MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
      return ret;
    }
    inTensors.push_back(tensor);
  }
  for (size_t i = 0; i < subGraphDef->outputIndex()->size(); i++) {
    auto index = size_t(subGraphDef->outputIndex()->GetAs<uint32_t>(i));
    MS_ASSERT(tensors.size() > index);
    outTensors.push_back(tensors.at(index));
  }
  return 0;
}

int OrderedKernels::SortKernels() {
  std::vector<tensor::Tensor *> sink_tensors;
  for (auto *tensor : tensors) {
    if (tensor->IsConst()) {
      sink_tensors.push_back(tensor);
    }
  }
  std::vector<tensor::Tensor *> queue;
  do {
    for (auto *kernel : kernels) {
      bool isRunnable = true;
      for (auto *inTensor : kernel->GetInputs()) {
        if (!IsContain(sink_tensors, inTensor)) {
          // todo
        }
      }
    }
  } while (!queue.empty());
  return 0;
}
}  // namespace mindspore::device
