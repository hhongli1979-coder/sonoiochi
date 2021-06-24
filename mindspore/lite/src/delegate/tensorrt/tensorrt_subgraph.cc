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

#include "src/delegate/tensorrt/tensorrt_subgraph.h"
#include "src/delegate/delegate_utils.h"

namespace mindspore::lite {
static std::set<mindspore::schema::PrimitiveType> trt_specific_weight_nodes = {
  schema::PrimitiveType_Conv2DFusion,   schema::PrimitiveType_Conv2dTransposeFusion,
  schema::PrimitiveType_ScaleFusion,    schema::PrimitiveType_BatchNorm,
  schema::PrimitiveType_FullConnection, schema::PrimitiveType_InstanceNorm,
  schema::PrimitiveType_TileFusion,     schema::PrimitiveType_PadFusion,
  schema::PrimitiveType_Transpose,      schema::PrimitiveType_Gather};
TensorRTSubGraph::~TensorRTSubGraph() {
  if (builder_ != nullptr) {
    delete builder_;
    builder_ = nullptr;
  }
}

int TensorRTSubGraph::Prepare() {
  if (builder_ == nullptr || builder_->NetworkCnt() == 0) {
    MS_LOG(ERROR) << "TensorRTSubGraph invalid prepare state.";
    return RET_ERROR;
  }
  allocator_ = new TensorRTAllocator();
  if (batch_size <= 0) {
    MS_LOG(ERROR) << "TensorRTSubGraph has invalid batch size.";
    return RET_ERROR;
  }
  auto ret = builder_->CreateExecutionContexts();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TensorRTSubGraph create context failed.";
    return ret;
  }
  auto inner_builder = builder_->GetNetwork()[0];
  int binding_num = inner_builder->engine_->getNbBindings();
  cuda_tensor_bindings_ = new (std::nothrow) void *[binding_num];
  if (cuda_tensor_bindings_ == nullptr) {
    MS_LOG(ERROR) << "malloc tensor binding array failed.";
    return RET_ERROR;
  }

  for (auto tensor : inputs_) {
    auto device_ptr = allocator_->MallocDeviceMem(tensor);
    int index = inner_builder->engine_->getBindingIndex(tensor->tensor_name().c_str());
    cuda_tensor_bindings_[index] = device_ptr;
    trt_in_tensor_name_.push_back(tensor->tensor_name());
  }

  for (auto tensor : outputs_) {
    tensor->MutableData();
    auto device_ptr = allocator_->MallocDeviceMem(tensor);
    int index = inner_builder->engine_->getBindingIndex(tensor->tensor_name().c_str());
    cuda_tensor_bindings_[index] = device_ptr;
    trt_out_tensor_name_.push_back(tensor->tensor_name());
  }
  return RET_OK;
}

int TensorRTSubGraph::Execute() {
  for (TensorRTBuilder::InnerBuilder *inner_builder : builder_->GetNetwork()) {
    for (size_t i = 0; i < inputs_.size(); i++) {
      allocator_->SyncMemInHostAndDevice(inputs_[i], trt_in_tensor_name_[i], true);
    }
    auto ret = inner_builder->context_->execute(batch_size, cuda_tensor_bindings_);
    if (!ret) {
      MS_LOG(ERROR) << "TensorRT execute failed.";
      return RET_ERROR;
    }
    for (size_t i = 0; i < outputs_.size(); i++) {
      allocator_->SyncMemInHostAndDevice(outputs_[i], trt_out_tensor_name_[i], false);
    }
  }

  return RET_OK;
}

nvinfer1::ITensor *FindTensorRTInputs(TensorRTOp *cur_op, tensor::MSTensor *in_tensor) {
  for (auto input_op : cur_op->in_ops()) {
    for (size_t i = 0; i < input_op->outputs().size(); i++) {
      auto out_tensor = input_op->outputs().at(i);
      if (in_tensor == out_tensor) {
        return input_op->GetInnerOutTensor().at(i);
      }
    }
  }
  return nullptr;
}

int TensorRTSubGraph::BuildTensorRTGraph() {
  MS_ASSERT(!all_ops_.empty());
  // Connect NetWork.
  int ret;
  for (auto cur_op : all_ops_) {
    for (auto in_tensor : cur_op->inputs()) {
      // Data From CPU
      if (IsSubGraphInputTensor(this->inputs(), in_tensor)) {
        auto cuda_dtype = GetCudaTypeByMsType(in_tensor->data_type());
        if (static_cast<int>(cuda_dtype) == -1) {
          MS_LOG(ERROR) << "Unsupported input data type " << in_tensor->data_type();
          return RET_ERROR;
        }
        auto trt_tensor = builder_->GetNetwork()[0]->network_->addInput(in_tensor->tensor_name().c_str(), cuda_dtype,
                                                                        GetCudaDimsByMsShape(in_tensor->shape()));
        cur_op->AddInnerInTensors(trt_tensor);
        continue;
      }

      auto trt_tensor = FindTensorRTInputs(cur_op, in_tensor);
      // weight tensor
      if (trt_tensor == nullptr) {
        if (trt_specific_weight_nodes.find(cur_op->type()) == trt_specific_weight_nodes.end()) {
          if (in_tensor == nullptr) {
            MS_LOG(ERROR) << "Weight Tensor is nullptr.";
            return RET_ERROR;
          }
          trt_tensor = lite::CreateConstantTensorFromMS(builder_->GetNetwork()[0]->network_, in_tensor);
          cur_op->AddInnerInTensors(trt_tensor);
        }
      } else {
        cur_op->AddInnerInTensors(trt_tensor);
      }
    }

    ret = cur_op->AddInnerOp(builder_->GetNetwork()[0]->network_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Add op failed in TensorRT network";
      return RET_ERROR;
    }
  }

  // Mark NetWork Output Tensor.
  for (auto out_tensor : outputs_) {
    for (auto out_op : this->out_ops_) {
      for (size_t index = 0; index < out_op->outputs().size(); index++) {
        if (out_op->outputs()[index] == out_tensor) {
          out_op->GetInnerOutTensor()[index]->setName(out_tensor->tensor_name().c_str());
          builder_->GetNetwork()[0]->network_->markOutput(*out_op->GetInnerOutTensor()[index]);
        }
      }
    }
  }

  ret = BuildEngine();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Create engine failed in TensorRT network";
    return ret;
  }
  return RET_OK;
}

int TensorRTSubGraph::Init() {
  auto ret = GetGraphInOutOps(inputs_, outputs_, in_ops_, out_ops_, all_ops_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Get NPU subgraph input and output ops failed.";
    return RET_ERROR;
  }

  builder_ = new (std::nothrow) TensorRTBuilder();
  if (builder_ == nullptr) {
    MS_LOG(ERROR) << "TensorRTBuilder create failed.";
    return RET_ERROR;
  }

  // TODO only create one network, what if many network?
  ret = builder_->AddNetwork(has_preprocess);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TensorRTBuilder init failed.";
    return ret;
  }

  // TODO tmp no batch size
  // batch_size = subgraph_in_ops[0]->inputs()[0]->shape()[0];
  // std::cout << "liuxu subgrap batch_size: " << batch_size << std::endl;
  return RET_OK;
}

int TensorRTSubGraph::BuildEngine() {
  // TODO config param
  // TODO only one
  auto ret = builder_->BuildEngine(builder_->GetNetwork()[0]);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Create engine failed in TensorRT network";
    return ret;
  }
  return RET_OK;
}
}  // namespace mindspore::lite