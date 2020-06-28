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

using mindspore::kernel::cpu::arm::LiteKernelMod;

namespace mindspore::device::cpu::arm {
Graph::Graph() = default;

Graph::~Graph() = default;

std::vector<SubGraph *> Graph::GetSubgraphs() const { return this->subGraphs; }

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
    auto *subGraph = SubGraph::CreateSubGraph(graphDef->subgraphs()->GetAs<lite::SubGraphDef>(i), context);
    if (nullptr == subGraph) {
      MS_LOG(ERROR) << "CreateSubGraph return nullptr";
      return -1;
    }
    this->subGraphs.emplace_back(subGraph);
  }
  // free graphbuf ?
  return 0;
}

SubGraph::SubGraph() = default;

SubGraph::~SubGraph() = default;

SubGraph *SubGraph::CreateSubGraph(const lite::SubGraphDef *subGraphDef, Context *context) {
  if (subGraphDef == nullptr) {
    MS_LOG(ERROR) << "The input subGraphDef is nullptr.";
    return nullptr;
  }
  auto subGraph = std::make_unique<SubGraph>();
  auto ret = subGraph->Build(subGraphDef, context);
  if (0 != ret) {
    MS_LOG(ERROR) << "Build SubGraph failed.";
    return nullptr;
  }
  return subGraph.release();
}

std::vector<LiteKernelMod *> SubGraph::GetKernels() const { return this->kernels; }

int SubGraph::Build(const lite::SubGraphDef *subGraphDef, Context *context) {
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

  // free tensors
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

int SubGraph::ConvertTensors(const lite::SubGraphDef *subGraphDef) {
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
      auto *srcData = tensorDef->data()->data();
      MS_ASSERT(tensor->Size() == tensorDef->data()->size());
      //      (void) memcpy(data, srcData, tensorDef->data()->size());
      // no copy data, do copy when call LiteKernel::Init
      tensor->SetData(const_cast<unsigned char *>(tensorDef->data()->data()));
    }
    this->tensors.emplace_back(tensor);
  }
  packedTensors.resize(tensors.size());
  for (size_t i = 0; i < tensors.size(); i++) {
    auto *srcTensor = tensors.at(i);
    packedTensors.at(i) = new tensor::Tensor(srcTensor->type(), srcTensor->shape());
  }
  return 0;
}

int SubGraph::ConvertKernels(const lite::SubGraphDef *subGraphDef, Context *context) {
  uint32_t kernelCount = subGraphDef->nodes()->size();
  for (uint32_t i = 0; i < kernelCount; i++) {
    auto opDef = subGraphDef->nodes()->GetAs<lite::OpDef>(i);
    std::vector<const tensor::Tensor *> inputs;
    std::vector<const tensor::Tensor *> outputs;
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

int SubGraph::InitGraphInOutTensor(const lite::SubGraphDef *subGraphDef) {
  for (size_t i = 0; i < subGraphDef->inputIndex()->size(); i++) {
    auto index = size_t(subGraphDef->inputIndex()->GetAs<uint32_t>(i));
    MS_ASSERT(packedTensors.size() > index);
    graphInTensors.push_back(packedTensors.at(index));
  }
  for (size_t i = 0; i < subGraphDef->outputIndex()->size(); i++) {
    auto index = size_t(subGraphDef->outputIndex()->GetAs<uint32_t>(i));
    MS_ASSERT(packedTensors.size() > index);
    graphOutTensors.push_back(packedTensors.at(index));
  }
  return 0;
}

int SubGraph::SortKernels() {
  std::vector<tensor::Tensor *> sink_tensors;
  for (auto *tensor : packedTensors) {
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
}  // namespace mindspore::device::cpu::arm
