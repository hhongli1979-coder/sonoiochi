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
#include "include/errorcode.h"
#include "src/lite_session.h"
#include "utils/log_adapter.h"
#include "src/scheduler.h"
#include "src/runtime/runtime_api.h"
#include "src/runtime/allocator.h"
#include "src/executor.h"
#if SUPPORT_GPU
#include "src/runtime/opencl/opencl_runtime.h"
#endif

namespace mindspore {
namespace lite {
int LiteSession::ConvertTensors(const lite::Model *model) {
  MS_EXCEPTION_IF_NULL(model);
  auto meta_graph = model->GetMetaGraph();
  MS_EXCEPTION_IF_NULL(meta_graph);
  uint32_t tensorCount = meta_graph->allTensors()->size();
  for (uint32_t i = 0; i < tensorCount; i++) {
    auto *srcTensor = meta_graph->allTensors()->GetAs<schema::Tensor>(i);
    if (srcTensor == nullptr) {
      MS_LOG(ERROR) << i << "th tensor in meta_graph is nullptr";
      return RET_NULL_PTR;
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
    auto *dstTensor = new tensor::Tensor(TypeId(dataType), shape, srcTensor->format(), srcTensor->nodeType());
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
  return RET_OK;
}

int LiteSession::ConvertKernels(const lite::Model *model, Context *context) {
  //  MS_EXCEPTION_IF_NULL(model);
  //  auto meta_graph = model->GetMetaGraph();
  //  MS_EXCEPTION_IF_NULL(meta_graph);
  //  uint32_t kernelCount = meta_graph->nodes()->size();
  //  for (uint32_t i = 0; i < kernelCount; i++) {
  //    auto cNode = meta_graph->nodes()->GetAs<schema::CNode>(i);
  //    std::vector<tensor::Tensor *> inputs;
  //    std::vector<tensor::Tensor *> outputs;
  //    auto inIndexes = cNode->inputIndex();
  //    for (size_t j = 0; j < inIndexes->size(); j++) {
  //      inputs.emplace_back(this->tensors.at(size_t(inIndexes->GetAs<uint32_t>(j))));
  //    }
  //    auto outIndexes = cNode->outputIndex();
  //    for (size_t j = 0; j < outIndexes->size(); j++) {
  //      outputs.emplace_back(this->tensors.at(size_t(outIndexes->GetAs<uint32_t>(j))));
  //    }
  //    const auto *primitive = model->GetOp(cNode->name()->str());
  //    if (primitive == nullptr) {
  //      MS_LOG(ERROR) << "Op " << cNode->name()->str() << " should exist in model";
  //      return RET_ERROR;
  //    }
  //    auto ret = primitive->InferShape(inputs, outputs);
  //    if (0 != ret) {
  //      MS_LOG(ERROR) << "InferShape failed, node : " << cNode->name()->str();
  //      return ret;
  //    }
  //    auto *kernel = lite::KernelFactory::GetInstance()->GetKernel(inputs, outputs, cNode, context);
  //    if (nullptr == kernel) {
  //      MS_LOG(ERROR) << "Create kernel return nullptr, name: " << cNode->name()->str()
  //                    << ", type: " << schema::EnumNamePrimitiveType(cNode->primitive()->value_type());
  //      return RET_ERROR;
  //    }
  //    kernels.emplace_back(kernel);
  //  }
  return RET_OK;
}

void LiteSession::InitGraphInOutTensor(const lite::Model *model) {
  auto meta_graph = model->GetMetaGraph();
  for (size_t i = 0; i < meta_graph->inputIndex()->size(); i++) {
    auto index = size_t(meta_graph->inputIndex()->GetAs<uint32_t>(i));
    MS_ASSERT(tensors.size() > index);
    auto *tensor = tensors.at(index);
    MS_ASSERT(nullptr != tensor);
    MS_ASSERT(nullptr != this.context);
    auto ms_tensor = new tensor::LiteTensor(tensor);
    MS_ASSERT(nullptr != ms_tensor);
    inputs.push_back(ms_tensor);
  }
  for (size_t i = 0; i < meta_graph->outputIndex()->size(); i++) {
    auto index = size_t(meta_graph->outputIndex()->GetAs<uint32_t>(i));
    MS_ASSERT(tensors.size() > index);
    auto *tensor = tensors.at(index);
    MS_ASSERT(nullptr != tensor);
    auto ms_tensor = new tensor::LiteTensor(tensor);
    outputs.push_back(ms_tensor);
  }
}

int LiteSession::CompileGraph(Model *model) {
  // model.MetaGraph ==> kernels　
  if (model == nullptr) {
    MS_LOG(ERROR) << "The input model is nullptr.";
    return RET_PARAM_INVALID;
  }

  auto ret = ConvertTensors(model);
  if (0 != ret) {
    MS_LOG(ERROR) << "ConvertTensors failed: " << ret;
    return ret;
  }

  InitGraphInOutTensor(model);

  // scheduler kernels
  Scheduler scheduler(context);
  ret = scheduler.Schedule(model, &tensors, &kernels);
  if (0 != ret) {
    MS_LOG(ERROR) << "Schedule kernels failed: " << ret;
    return ret;
  }

  kernel::LiteKernelUtil::TopologicalSortKernels(kernels);

  // todo hangangqiang
  //  model->FreeGraph();
  return RET_OK;
}

std::vector<tensor::MSTensor *> LiteSession::GetInputs() { return this->inputs; }

int LiteSession::RunGraph() {
  MS_EXCEPTION_IF_NULL(this->context);
  Executor executor;
  return executor.Run(this->inputs, this->outputs, this->kernels, this->context->allocator.get());
}

int LiteSession::RunGraph(const kernel::KernelCallBack &before, const kernel::KernelCallBack &after) {
  MS_EXCEPTION_IF_NULL(this->context);
  Executor executor;
  return executor.Run(this->inputs, this->outputs, this->kernels, this->context->allocator.get(), before, after);
}

std::vector<tensor::MSTensor *> LiteSession::GetOutputs() { return this->outputs; }

LiteSession::LiteSession(Context *context) { Init(context); }

void LiteSession::Init(Context *context) {
  MS_EXCEPTION_IF_NULL(context);
  this->context = new Context;
  this->context->cpuBindMode = context->cpuBindMode;
  this->context->threadNum = context->threadNum;
  this->context->deviceCtx.type = context->deviceCtx.type;
  this->context->allocator = std::make_shared<DefaultAllocator>();
  ConfigThreadPool(context->cpuBindMode, context->threadNum);

  // todo: temp code
#if SUPPORT_GPU
  if (context->deviceCtx.type == DT_GPU) {
    auto opencl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
    opencl_runtime->Init();
  }
#endif
}

void LiteSession::BindThread(bool ifBind) {
  if (this->context->cpuBindMode != NO_BIND) {
    DoAllThreadBind(ifBind, static_cast<int>(this->context->cpuBindMode));
  }
}

LiteSession::~LiteSession() {
  for (auto *tensor : tensors) {
    delete tensor;
  }
  for (auto *input : inputs) {
    ((tensor::LiteTensor *)input)->SetTensorImpl(nullptr);
    delete input;
  }
  for (auto *output : outputs) {
    ((tensor::LiteTensor *)output)->SetTensorImpl(nullptr);
    delete output;
  }
  for (auto *kernel : kernels) {
    delete kernel;
  }
}
}  // namespace lite

session::LiteSession *session::LiteSession::CreateSession(lite::Context *context) {
  return new lite::LiteSession(context);
}
}  // namespace mindspore
