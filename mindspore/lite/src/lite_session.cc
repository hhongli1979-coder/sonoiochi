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

#include <vector>
#include "include/lite_session.h"
#include "utils/log_adapter.h"
#include "src/kernel_factory.h"
#include "src/scheduler.h"
#include "src/runtime/runtime_api.h"

namespace mindspore::lite {
int LiteSession::ConvertTensors(const lite::Model *model) {
  MS_EXCEPTION_IF_NULL(model);
  auto meta_graph = model->GetMetaGraph();
  MS_EXCEPTION_IF_NULL(meta_graph);
  uint32_t tensorCount = meta_graph->allTensors()->size();
  for (uint32_t i = 0; i < tensorCount; i++) {
    auto *srcTensor = meta_graph->allTensors()->GetAs<schema::Tensor>(i);
    if (srcTensor == nullptr) {
      MS_LOG(ERROR) << i << "th tensor in meta_graph is nullptr";
      return -1;
    }
    std::vector<int> shape;
    if (srcTensor->dims() == nullptr) {
      MS_LOG(DEBUG) << "Dims of " << i << "th tensor is nullptr";
    } else {
      if (srcTensor->nodeType() == schema::NodeType_ValueNode) {
        for (size_t j = 0; j < srcTensor->dims()->size(); j++) {
          shape.push_back(srcTensor->dims()->data()[j]);
        }
      }
    }
    int dataType = srcTensor->dataType();
    auto *dstTensor = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape, srcTensor->nodeType());
    if (srcTensor->nodeType() == schema::NodeType_ValueNode && srcTensor->data() != nullptr &&
        srcTensor->data()->size() > 0) {
      if (shape.empty()) {
        shape.push_back(1);
      }
      MS_ASSERT(data != nullptr);
      MS_ASSERT(dstTensor->Size() == srcTensor->data()->size());
      // no copy data, do copy when call LiteKernel::Init
      dstTensor->SetData(const_cast<unsigned char *>(srcTensor->data()->data()));
    }
    this->tensors.emplace_back(dstTensor);
  }
  return 0;
}

int LiteSession::ConvertKernels(const lite::Model *model, Context *context) {
  MS_EXCEPTION_IF_NULL(model);
  auto meta_graph = model->GetMetaGraph();
  MS_EXCEPTION_IF_NULL(meta_graph);
  uint32_t kernelCount = meta_graph->nodes()->size();
  for (uint32_t i = 0; i < kernelCount; i++) {
    auto cNode = meta_graph->nodes()->GetAs<schema::CNode>(i);
    std::vector<tensor::Tensor *> inputs;
    std::vector<tensor::Tensor *> outputs;
    auto inIndexes = cNode->inputIndex();
    for (size_t j = 0; j < inIndexes->size(); j++) {
      inputs.emplace_back(this->tensors.at(size_t(inIndexes->GetAs<uint32_t>(j))));
    }
    auto outIndexes = cNode->outputIndex();
    for (size_t j = 0; j < outIndexes->size(); j++) {
      outputs.emplace_back(this->tensors.at(size_t(outIndexes->GetAs<uint32_t>(j))));
    }
    const auto *primitive = model->GetOp(cNode->name()->str());
    auto ret = primitive->InferShape(inputs, outputs);
    if (0 != ret) {
      MS_LOG(ERROR) << "InferShape failed, node : " << cNode->name()->str();
      return ret;
    }
    auto *kernel = lite::KernelFactory::GetInstance()->GetOp(inputs, outputs, cNode, context);
    if (nullptr == kernel) {
      MS_LOG(ERROR) << "Create kernel return nullptr, name: " << cNode->name()->str()
                    << ", type: " << schema::EnumNamePrimitiveType(cNode->primitive()->value_type());
      return -1;
    }
    kernels.emplace_back(kernel);
  }
  return 0;
}

int InitGraphInOutTensor(const lite::Model *model) {
  //  for (size_t i = 0; i < subGraphDef->inputIndex()->size(); i++) {
  //    auto index = size_t(subGraphDef->inputIndex()->GetAs<uint32_t>(i));
  //    MS_ASSERT(tensors.size() > index);
  //    auto *tensor = tensors.at(index);
  //    MS_ASSERT(nullptr != tensor);
  //    tensor->MallocData();
  //    auto ret = tensor->MallocData();
  //    if (0 != ret) {
  //      MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
  //      return ret;
  //    }
  //    inTensors.push_back(tensor);
  //  }
  //  for (size_t i = 0; i < subGraphDef->outputIndex()->size(); i++) {
  //    auto index = size_t(subGraphDef->outputIndex()->GetAs<uint32_t>(i));
  //    MS_ASSERT(tensors.size() > index);
  //    outTensors.push_back(tensors.at(index));
  //  }
  return 0;
}

LiteSession *LiteSession::CreateSession(lite::Context *context) { return new LiteSession(context); }

int LiteSession::CompileGraph(const Model *model) {
  // model.MetaGraph ==> kernels　
  if (model == nullptr) {
    MS_LOG(ERROR) << "The input model is nullptr.";
    return -1;
  }

  auto ret = ConvertTensors(model);
  if (0 != ret) {
    MS_LOG(ERROR) << "ConvertTensors failed: " << ret;
    return ret;
  }

  ret = ConvertKernels(model, context);
  if (0 != ret) {
    MS_LOG(ERROR) << "ConvertKernels failed: " << ret;
    return ret;
  }

  ret = InitGraphInOutTensor(model);
  if (0 != ret) {
    MS_LOG(ERROR) << "InitGraphInOutTensor failed: " << ret;
    return ret;
  }
  // scheduler kernels
  Scheduler scheduler(context);
  ret = scheduler.Schedule(&kernels);
  if (0 != ret) {
    MS_LOG(ERROR) << "Schedule kernels failed: " << ret;
    return ret;
  }
  return 0;
}

std::vector<tensor::MSTensor *> LiteSession::GetInputs() {}

std::vector<mindspore::tensor::MSTensor *> LiteSession::RunGraph() {}

std::vector<tensor::MSTensor *> LiteSession::GetOutputs() {}
}  // namespace mindspore::lite
