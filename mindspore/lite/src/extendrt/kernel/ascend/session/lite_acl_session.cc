/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "extendrt/kernel/ascend/session/lite_acl_session.h"

#include "extendrt/mock/lite_runtime/converters.h"
#include "extendrt/session/factory.h"
#include "extendrt/utils/runtime_utils.h"
#include "extendrt/utils/tensor_utils.h"
#include "src/litert/lite_model.h"
#include "src/litert/tensor_category.h"
#include "src/common/tensor_util.h"
#include "src/litert/weight_decoder.h"

namespace mindspore {
namespace {
std::mutex g_build_graph_mutex;
}

Status LiteAclSession::Init(const std::shared_ptr<Context> &context, const ConfigInfos &config_info) {
  MS_LOG(INFO) << "LiteAclSession::Init";
  context_ = context;
  return kSuccess;
}

Status LiteAclSession::CompileGraph(FuncGraphPtr graph, const void *data, size_t size, uint32_t *) {
  MS_LOG(ERROR) << "LiteAclSession not support mindir and FuncGraph";
  return kLiteNotSupport;
}

Status LiteAclSession::CompileGraph(const void *model_data, size_t data_size, uint32_t *) {
  MS_LOG(INFO) << "LiteAclSession::CompileGraph begin";
  // This lock can be removed when LiteRT supports concurrent multithreading compilation.
  std::lock_guard<std::mutex> lock(g_build_graph_mutex);
  // Lite infer session do not use graph, just use data and size
  MS_EXCEPTION_IF_NULL(model_data);
  MS_EXCEPTION_IF_ZERO("size", data_size);
  model_ = lite::ImportFromBuffer(static_cast<const char *>(model_data), data_size, true);
  MS_EXCEPTION_IF_NULL(model_);

  auto nodes = model_->graph_.all_nodes_;
  if (nodes.size() != 1) {
    MS_LOG(ERROR) << "ms lite model in acl only support one node graph";
    return kLiteNotSupport;
  }
  auto acl_custom_node = nodes.at(0);
  if (acl_custom_node == nullptr) {
    MS_LOG(ERROR) << "custom node is nullptr";
    return kLiteNullptr;
  }
  if (acl_custom_node->node_type_ != schema::PrimitiveType_Custom) {
    MS_LOG(ERROR) << "ms lite model in acl only support Custom ops";
    return kLiteNotSupport;
  }
  auto primitive_val = static_cast<const schema::Primitive *>(acl_custom_node->primitive_)->value_as_Custom();
  if (primitive_val == nullptr || primitive_val->type() == nullptr) {
    MS_LOG(ERROR) << "get custom node primitive is nullptr";
    return kLiteNullptr;
  }
  auto custom_type = primitive_val->type()->str();
  if (custom_type != "ACL") {
    MS_LOG(ERROR) << "ms lite model in acl only support custom ops with custom_type ACL";
    return kLiteNotSupport;
  }

  tensors_ = ConvertTensors(reinterpret_cast<const lite::LiteModel *>(model_));
  inputs_ = GetTensors(model_->graph_.input_indices_, tensors_);
  outputs_ = GetTensors(model_->graph_.output_indices_, tensors_);

  auto node_inputs = GetTensors(acl_custom_node->input_indices_, tensors_);
  auto node_outputs = GetTensors(acl_custom_node->output_indices_, tensors_);

  auto om_input = node_inputs.back();
  // TODO: add acl_option
  model_infer_ = std::make_shared<kernel::acl::ModelInfer>(nullptr);
  if (model_infer_ == nullptr) {
    MS_LOG(ERROR) << "Create ModelInfer failed.";
    return kLiteError;
  }
  if (!model_infer_->Init()) {
    MS_LOG(ERROR) << "Model infer init failed.";
    return kLiteError;
  }
  if (!model_infer_->Load(om_input->data(), om_input->Size())) {
    MS_LOG(ERROR) << "Load om data failed.";
    return kLiteError;
  }

  return kSuccess;
}

std::vector<lite::Tensor *> LiteAclSession::ConvertTensors(const lite::LiteModel *model) {
  std::vector<lite::Tensor *> dst_tensors;
  for (uint32_t index = 0; index < model->graph_.all_tensors_.size(); index++) {
    auto *src_tensor = model->graph_.all_tensors_.at(index);
    if (src_tensor == nullptr) {
      MS_LOG(ERROR) << index << "th tensor in model is nullptr";
      return {};
    }
    auto *dst_tensor = ConvertTensor(*src_tensor);
    if (dst_tensor == nullptr) {
      MS_LOG(ERROR) << "Convert new " << index << "th tensor failed!";
      return {};
    }
    auto ret = ConvertTensorsData(model, index, dst_tensor);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Convert data of " << index << "th tensor failed";
      delete dst_tensor;
      return {};
    }
    dst_tensors.emplace_back(dst_tensor);
  }
  return dst_tensors;
}

lite::Tensor *LiteAclSession::ConvertTensor(const schema::Tensor &src_tensor) {
  int32_t data_type = src_tensor.dataType();
  if (data_type <= kTypeUnknown || data_type >= kMonadTypeEnd) {
    MS_LOG(ERROR) << "invalid data type. " << data_type;
    return nullptr;
  }
  auto src_category = lite::TensorCategory(src_tensor);
  std::vector<int> shape;
  if (src_tensor.dims() == nullptr) {
    MS_LOG(DEBUG) << "Dims of src_tensor is nullptr";
  }
  if (src_tensor.dims() != nullptr) {
    if (src_tensor.dataType() == kObjectTypeString && src_tensor.data() != nullptr) {
      shape.push_back(src_tensor.data()->size());
    } else {
      for (size_t j = 0; j < src_tensor.dims()->size(); j++) {
        shape.push_back(src_tensor.dims()->data()[j]);
      }
    }
    if (std::any_of(shape.begin(), shape.end(), [](const int &element) { return element < 0 && element != -1; })) {
      MS_LOG(ERROR) << "Dims of src_tensor is unsupported";
      return nullptr;
    }
  }
  lite::Tensor *dst_tensor = nullptr;
  if (TypeId(data_type) == kObjectTypeTensorType) {
    MS_CHECK_TRUE_RET(src_tensor.data() != nullptr, nullptr);
    MS_CHECK_TRUE_RET(src_tensor.data()->size() > 0, nullptr);
    auto src_data = src_tensor.data()->data();
    dst_tensor = lite::CreateTensorList(shape, src_category, src_data);
  } else {
    dst_tensor = new (std::nothrow)
      lite::Tensor(TypeId(data_type), shape, static_cast<mindspore::Format>(src_tensor.format()), src_category);
  }
  if (src_tensor.name() != nullptr) {
    dst_tensor->set_tensor_name(src_tensor.name()->str());
  }
  auto compress_type = static_cast<lite::CompressType>(src_tensor.weightQuantCompressType());
  if (compress_type == lite::kFSEInfer) {
    dst_tensor->set_compress_type(static_cast<lite::CompressType>(compress_type));
    dst_tensor->set_compressed_size(src_tensor.data()->size());
  }
  return dst_tensor;
}

int LiteAclSession::ConvertTensorsData(const lite::LiteModel *model, size_t tensor_index, lite::Tensor *dst_tensor) {
  MS_ASSERT(model != nullptr);
  MS_ASSERT(dst_tensor != nullptr);
  auto src_tensor = model->GetSchemaTensor(tensor_index);
  if (src_tensor == nullptr || src_tensor->handler() == nullptr || src_tensor->data() == nullptr ||
      src_tensor->length() == 0) {
    MS_LOG(DEBUG) << "No valid data converted.";
    return RET_OK;
  }

  /* tensor list convert */
  if (dst_tensor->data_type() == kObjectTypeTensorType) {
    const int *src_data = reinterpret_cast<const int *>(src_tensor->data());
    return DecodeTensorLsit(dst_tensor, src_data, src_tensor->length());
  }

  /* normal tensor check */
  auto shape_info = dst_tensor->shape();
  if (shape_info.end() !=
      std::find_if(shape_info.begin(), shape_info.end(), [](const int shape) { return shape <= 0; })) {
    MS_LOG(ERROR) << "Invalid shape size, tensor name: " << src_tensor->handler()->name();
    return lite::RET_ERROR;
  }

  int compress_type = src_tensor->handler()->weightQuantCompressType();
  int ret = lite::RET_NO_CHANGE;
  if (compress_type != kFSEInfer) {
    ret = lite::WeightDecoder::DecompressTensor(*src_tensor, dst_tensor);
  }
  if (ret == lite::RET_NO_CHANGE) {
    if (dst_tensor->Size() == 0 || src_tensor->length() < dst_tensor->Size()) {
      MS_LOG(ERROR) << "Tensor data shape invalid";
      return lite::RET_ERROR;
    }
    auto data_pair = src_tensor->ReleaseData();
    dst_tensor->set_data(data_pair.second);
    dst_tensor->set_own_data(data_pair.first);
  } else if (ret != RET_OK) {
    MS_LOG(ERROR) << "Decompress tensor data failed: " << ret;
    return ret;
  }
  return RET_OK;
}

std::vector<lite::Tensor *> LiteAclSession::GetTensors(std::vector<uint32_t> tensor_indexes,
                                                       std::vector<lite::Tensor *> tensors) {
  std::vector<lite::Tensor *> dst_tensors;
  std::transform(tensor_indexes.begin(), tensor_indexes.end(), std::back_insert_iterator(dst_tensors),
                 [tensors](auto index) { return tensors.at(index); });
  return dst_tensors;
}

Status LiteAclSession::RunGraph(uint32_t, const std::vector<tensor::Tensor> &inputs,
                                std::vector<tensor::Tensor> *outputs) {
  MS_LOG(INFO) << "LiteAclSession::RunGraph with input and outputs";
  MS_EXCEPTION_IF_NULL(outputs);
  MS_EXCEPTION_IF_NULL(model_infer_);

  auto ret = TensorUtils::CopyDataToInnerTensors(inputs, inputs_);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "DefaultInferSession::RunGraph Copy Data Pointer to input tensors failed";
    return ret;
  }

  auto kernel_inputs = CloudTensorUtils::LiteTensorToKernelTensorPtrVec(inputs_);
  auto kernel_outputs = CloudTensorUtils::LiteTensorToKernelTensorPtrVec(outputs_);

  // if (!load_model_) {
  //   MS_LOG(ERROR) << "Init custom ascend kernel has been not ready.";
  //   return false;
  // }
  if (!model_infer_->Inference(kernel_inputs, kernel_outputs)) {
    MS_LOG(ERROR) << "Custom kernel execute failed.";
    return kLiteError;
  }

  MS_LOG(DEBUG) << "Run graph success.";
  return kSuccess;
}

Status LiteAclSession::RunGraph(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs,
                                std::vector<tensor::Tensor> *outputs, const MSKernelCallBack &before,
                                const MSKernelCallBack &after) {
  return RunGraph(graph_id, inputs, outputs);
}

std::vector<MutableTensorImplPtr> LiteAclSession::GetOutputs(uint32_t) {
  std::vector<MutableTensorImplPtr> output_tensors;
  for (auto &output : outputs_) {
    auto impl = std::make_shared<LiteTensorImpl>(output);
    output_tensors.emplace_back(impl);
  }
  return output_tensors;
}

std::vector<MutableTensorImplPtr> LiteAclSession::GetInputs(uint32_t) {
  std::vector<MutableTensorImplPtr> input_tensors;
  for (auto &input : inputs_) {
    auto impl = std::make_shared<LiteTensorImpl>(input);
    input_tensors.emplace_back(impl);
  }
  return input_tensors;
}

std::vector<std::string> LiteAclSession::GetOutputNames(uint32_t) {
  std::vector<std::string> output_names;
  std::transform(outputs_.begin(), outputs_.end(), std::back_inserter(output_names),
                 [](auto tensor) { return tensor->tensor_name(); });
  return output_names;
}

std::vector<std::string> LiteAclSession::GetInputNames(uint32_t) {
  std::vector<std::string> input_names;
  std::transform(inputs_.begin(), inputs_.end(), std::back_inserter(input_names),
                 [](auto tensor) { return tensor->tensor_name(); });
  return input_names;
}
MutableTensorImplPtr LiteAclSession::GetOutputByTensorName(uint32_t graph_id, const std::string &name) {
  for (auto &output : outputs_) {
    if (output->tensor_name() == name) {
      return std::make_shared<LiteTensorImpl>(output);
    }
  }
  return nullptr;
}

MutableTensorImplPtr LiteAclSession::GetInputByTensorName(uint32_t graph_id, const std::string &name) {
  for (auto &input : inputs_) {
    if (input->tensor_name() == name) {
      return std::make_shared<LiteTensorImpl>(input);
    }
  }
  return nullptr;
}

static std::shared_ptr<InferSession> LiteAclSessionCreator(const std::shared_ptr<Context> &ctx,
                                                           const ConfigInfos &config_infos) {
  auto session = std::make_shared<LiteAclSession>();
  session->Init(ctx);
  return session;
}
REG_SESSION(kLiteAclSession, LiteAclSessionCreator);
}  // namespace mindspore
