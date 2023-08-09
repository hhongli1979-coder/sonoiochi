/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "tools/converter/quantizer/quant_helper/gptq_transform.h"
#include "tools/common/node_util.h"
#include "tools/converter/converter_metagraph.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "include/errorcode.h"
#include "tools/converter/quantizer/eigen_util.h"
#include "tools/converter/quantizer/quant_helper/faster_quantizer.h"
#include "tools/converter/preprocess/image_preprocess.h"
#include "ops/mat_mul.h"

namespace mindspore::lite::quant {
GPTQTransform::~GPTQTransform() {
  if (meta_graph_ != nullptr) {
    delete meta_graph_;
    meta_graph_ = nullptr;
  }
}
int GPTQTransform::FilterWeightNode(const FuncGraphPtr &func_graph,
                                    const std::set<PrimitivePtr> support_weight_quant_types,
                                    std::map<std::string, std::unique_ptr<WeightInfo>> *weights) {
  for (auto &cnode : func_graph->GetOrderedCnodes()) {
    // filter matmul op
    if (!CheckNodeInSet(cnode, support_weight_quant_types)) {
      continue;
    }
    MS_LOG(INFO) << cnode->fullname_with_scope() << " start gptq quantization.";
    for (size_t i = 1; i < cnode->size(); i++) {
      auto input_node = cnode->input(i);
      MS_CHECK_TRUE_RET(input_node != nullptr, RET_NULL_PTR);
      if (!input_node->isa<mindspore::Parameter>() || !input_node->cast<ParameterPtr>()->has_default()) {
        continue;
      }
      weight_b_ = (i == (kWeightIndex + kPrimOffset));
      auto weight_tensor_name = input_node->fullname_with_scope();
      auto weight_info = std::make_unique<WeightInfo>();
      weights->insert(std::pair<std::string, std::unique_ptr<WeightInfo>>(weight_tensor_name, std::move(weight_info)));
    }
  }
  return RET_OK;
}

// extract weight params
int GPTQTransform::ExtractWeightParams(schema::MetaGraphT *meta_graph,
                                       std::map<std::string, std::unique_ptr<WeightInfo>> *weights) {
  for (auto &tensor : meta_graph->allTensors) {
    if (weights->find(tensor->name) == weights->end()) {
      continue;
    }
    MS_LOG(INFO) << "Extract weight params, tensor name: " << tensor->name;
    weights->at(tensor->name)->weight_data = reinterpret_cast<float *>(tensor->data.data());
    tensor->data = {};
    tensor->nodeType = NodeType_CNode;
  }
  return RET_OK;
}

int GPTQTransform::CompileModel(std::shared_ptr<DynamicSession> dynamic_session, const schema::MetaGraphT *meta_graph,
                                const std::set<std::string> &weight_names) {
  CHECK_NULL_RETURN(dynamic_session);
  CHECK_NULL_RETURN(meta_graph);
  size_t length = 0;
  flatbuffers::FlatBufferBuilder builder(1024);
  auto packed_buffer = MetaGraphSerializer::GetMetaGraphPackedBuff(&builder, *meta_graph, &length);
  auto model = ImportFromBuffer(reinterpret_cast<const char *>(packed_buffer), length, true);
  CHECK_NULL_RETURN(model);
  dynamic_session->CompileGraph(model);
  dynamic_session->SetWeightsName(weight_names);

  // release model
  model->buf = nullptr;
  delete model;
  return RET_OK;
}

int GPTQTransform::GenerateInputData(lite::Tensor *tensor,
                                     const lite::preprocess::DataPreProcessParam &preprocess_param) {
  return preprocess::PreProcessBatch(preprocess_param, tensor->tensor_name(), tensor);
}

bool GPTQTransform::CheckTensorDtype(const lite::Tensor &input_tensor, const lite::Tensor &weight_tensor) {
  if (input_tensor.data_type() != kNumberTypeFloat32 && input_tensor.data_type() != kNumberTypeFloat) {
    MS_LOG(ERROR) << input_tensor.tensor_name() << ", input tensor data_type not supported.";
    return false;
  }
  if (weight_tensor.data_type() != kNumberTypeFloat32 && weight_tensor.data_type() != kNumberTypeFloat) {
    MS_LOG(ERROR) << input_tensor.tensor_name() << ", weight tensor data_type not supported.";
    return false;
  }
  return true;
}

int GPTQTransform::GetMatMulDeep(const std::vector<int> &weight_dims, const MatMulParameter *op_param, bool weight_b) {
  // input a
  if (!weight_b) {
    if (op_param->a_transpose_) {
      return weight_dims[0];
    } else {
      return weight_dims[1];
    }
  } else {
    if (op_param->b_transpose_) {
      return weight_dims[1];
    } else {
      return weight_dims[0];
    }
  }
}

int GPTQTransform::DequantWeight(WeightInfo *weight_info, const lite::Tensor *weight_tensor, int prefer_dim) {
  auto dims = weight_tensor->shape();
  for (int i = 0; i < weight_tensor->ElementsNum(); i++) {
    auto bucket_index = GetBucketIndex(dims, prefer_dim, i);
    MS_CHECK_GT(static_cast<int>(weight_info->quant_params.size()), bucket_index, RET_ERROR);
    auto quant_param = weight_info->quant_params.at(bucket_index);
    auto quant_data = weight_info->quant_data[i];
    weight_info->weight_data[i] = quant_param.scale * (quant_data - quant_param.zeroPoint);
  }
  return RET_OK;
}

int GPTQTransform::GetMatMulPreferDim(const std::vector<int> &dims, const MatMulParameter *op_param, bool weight_b) {
  size_t last_first_index = dims.size() - 1;
  size_t last_second_index = dims.size() - 2;
  // input a
  if (!weight_b) {
    if (op_param->a_transpose_) {
      return last_first_index;
    } else {
      return last_second_index;
    }
  } else {
    if (op_param->b_transpose_) {
      return last_second_index;
    } else {
      return last_first_index;
    }
  }
}

template <typename T>
int GPTQTransform::AddBatch(lite::Tensor *tensor, float *hessian_data, int deep, int batch_num, bool weight_b) {
  CHECK_NULL_RETURN(tensor);
  CHECK_NULL_RETURN(hessian_data);
  auto tensor_data = reinterpret_cast<T *>(tensor->MutableData());
  CHECK_NULL_RETURN(tensor_data);
  int nsamples = 0;
  MS_CHECK_TRUE_RET(!tensor->shape().empty(), RET_ERROR);
  int tmp = tensor->shape()[0];
  size_t data_size = deep * deep;
  for (size_t i = 0; i < data_size; i++) {
    *(hessian_data + i) = 0.0;
  }
  for (int batch_index = 0; batch_index < batch_num; batch_index++) {
    float *hessian_tmp = reinterpret_cast<float *>(malloc(data_size * sizeof(float)));
    MS_CHECK_TRUE_MSG(hessian_tmp != nullptr, RET_NULL_PTR, "Malloc hessian data failed.");

    auto batch_data = tensor_data + batch_index * tensor->ElementsNum();
    if (quant::CalculateHessianMatrix<T>(batch_data, hessian_tmp, tensor->shape()[0], tensor->shape()[1], weight_b) !=
        RET_OK) {
      MS_LOG(ERROR) << "Calculate Hessian matrix failed, tensor name: " << tensor->tensor_name()
                    << " batch index: " << batch_index;
      free(hessian_tmp);
      return RET_ERROR;
    }

    for (int32_t i = 0; i < deep; i++) {
      for (int32_t j = 0; j < deep; j++) {
        // self.H *= self.nsamples / (self.nsamples + tmp)
        *(hessian_data + i * deep + j) *= nsamples / (nsamples + tmp);
        // self.nsamples += tmp
        // self.H += (2 * inp.matmul(inp.t())) / self.nsamples
        *(hessian_data + i * deep + j) += *(hessian_tmp + i * deep + j) / (nsamples + tmp);
      }
    }
    nsamples += tmp;
    free(hessian_tmp);
  }
  return RET_OK;
}

int GPTQTransform::UpdateWeightNode(const FuncGraphPtr &func_graph,
                                    const std::set<PrimitivePtr> support_weight_quant_types,
                                    const std::map<std::string, std::unique_ptr<WeightInfo>> &weights) {
  for (auto &cnode : func_graph->GetOrderedCnodes()) {
    if (!CheckNodeInSet(cnode, support_weight_quant_types)) {
      continue;
    }
    for (size_t i = 1; i < cnode->size(); i++) {
      auto input_node = cnode->input(i);
      MS_CHECK_TRUE_RET(input_node != nullptr, RET_NULL_PTR);
      auto weight_tensor_name = input_node->fullname_with_scope();
      if (input_node->isa<mindspore::Parameter>() && weights.find(weight_tensor_name) != weights.end()) {
        auto weight_tensor =
          std::static_pointer_cast<tensor::Tensor>(input_node->cast<ParameterPtr>()->default_param());
        weight_tensor->set_data_type(kNumberTypeInt8);
        size_t new_size = weights.at(weight_tensor_name)->elements_num * sizeof(int8_t);
        if (new_size != static_cast<size_t>(weight_tensor->data().nbytes())) {
          MS_LOG(ERROR) << "Data size of tensor info is error, new_size: " << new_size
                        << ", weight nbytes: " << static_cast<size_t>(weight_tensor->data().nbytes());
          return RET_ERROR;
        }
        if (memcpy_s(weight_tensor->data_c(), weight_tensor->data().nbytes(),
                     weights.at(weight_tensor_name)->quant_data, new_size) != EOK) {
          MS_LOG(ERROR) << "memcpy data failed.";
          return RET_ERROR;
        }
        auto ret = UpdateDataType(input_node, kNumberTypeInt8);
        if (ret != RET_OK) {
          MS_LOG(ERROR) << input_node->fullname_with_scope() << " set new dtype failed.";
          return ret;
        }
        auto quantization_ptr =
          quant::ConvertQuantParamTToQuantizationParam(weights.at(weight_tensor_name)->quant_params);
        CHECK_NULL_RETURN(quantization_ptr);
        weight_tensor->set_quant_param(std::vector<std::shared_ptr<mindspore::QuantizationParam>>{quantization_ptr});

        auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
        CHECK_NULL_RETURN(primitive);
        primitive->AddAttr(quant::kQuantType, MakeValue(static_cast<int>(quant::QUANT_WEIGHT)));
      }
    }
  }
  return RET_OK;
}

int GPTQTransform::RunKernel() {
  auto beforeCallBack = [&](kernel::KernelExec *kernel, const MSCallBackParam &kernel_info, int sample_num) -> bool {
    if (support_schema_primitive_type_.find(kernel->type()) == support_schema_primitive_type_.end()) {
      return true;
    }
    auto in_tensors = kernel->in_tensors();
    MS_CHECK_TRUE_MSG(in_tensors.size() >= 2, false, "Input tensors size less than 2.");
    auto op_param = reinterpret_cast<MatMulParameter *>(kernel->op_parameter());
    lite::Tensor *input_tensor = nullptr;
    lite::Tensor *weight_tensor = nullptr;
    if (weight_b_) {
      input_tensor = in_tensors.at(kInputIndex);
      weight_tensor = in_tensors.at(kWeightIndex);
    } else {
      input_tensor = in_tensors.at(kWeightIndex);
      weight_tensor = in_tensors.at(kInputIndex);
    }
    if (!CheckTensorDtype(*input_tensor, *weight_tensor)) {
      MS_LOG(ERROR) << "CheckTensorDtype failed.";
      return false;
    }
    auto tensor_name = weight_tensor->tensor_name();
    if (weights_.find(tensor_name) == weights_.end()) {
      MS_LOG(ERROR) << "weights not exist, weight name: " << tensor_name;
      return false;
    }

    MS_LOG(INFO) << "Calculate Hessian matrix for tensor: " << input_tensor->tensor_name();
    int64_t deep = GetMatMulDeep(weight_tensor->shape(), op_param, weight_b_);
    size_t hessian_size = static_cast<size_t>(deep * deep);
    float *hessian_data = reinterpret_cast<float *>(malloc(hessian_size * sizeof(float)));
    MS_CHECK_TRUE_MSG(hessian_data != nullptr, false, "Malloc hessian data failed.");
    if (AddBatch<float>(input_tensor, hessian_data, deep, batch_num_, weight_b_) != RET_OK) {
      MS_LOG(ERROR) << "AddBatch failed, tensor name: " << input_tensor->tensor_name();
      return false;
    }
    auto &weight_info = weights_[tensor_name];
    CHECK_NULL_RETURN(weight_info);
    if (weight_info->quant_data != nullptr) {
      MS_LOG(INFO) << "weight already be quantized, tensor name: " << tensor_name;
      return true;
    }
    size_t elements_num = static_cast<size_t>(weight_tensor->ElementsNum());
    weight_info->elements_num = elements_num;
    weight_info->quant_data = reinterpret_cast<int8_t *>(malloc(sizeof(int8_t) * elements_num));
    MS_CHECK_TRUE_MSG(weight_info->quant_data != nullptr, RET_ERROR, "malloc quant data memory failed.");
    int bit_num = param_->commonQuantParam.bit_num;
    auto quantizer = std::make_unique<quant::FasterQuantizer>(weight_tensor, weight_info.get(), hessian_data, deep,
                                                              bit_num, weight_b_, op_param);
    if (quantizer->DoQuantize() != RET_OK) {
      MS_LOG(ERROR) << "FasterQuantizer failed.";
      return false;
    }
    // self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
    auto prefer_dim = GetMatMulPreferDim(weight_tensor->shape(), op_param, weight_b_);
    if (DequantWeight(weight_info.get(), weight_tensor, prefer_dim) != RET_OK) {
      MS_LOG(ERROR) << "DequantWeight failed.";
      return false;
    }
    weight_tensor->set_data(weight_info->weight_data, false);
    free(hessian_data);
    return true;
  };
  // set calibration data into tensor
  dynamic_session_->SetSampleNum(batch_num_);
  for (auto input_tensor : dynamic_session_->GetInputs()) {
    auto unit_size = input_tensor->Size();
    auto data = input_tensor->allocator()->Malloc(unit_size * batch_num_);
    input_tensor->set_data(data);
    if (GenerateInputData(input_tensor, param_->dataPreProcessParam) != RET_OK) {
      MS_LOG(ERROR) << "Generate input data failed, tensor name: " << input_tensor->tensor_name();
      return RET_ERROR;
    }
    MS_LOG(WARNING) << "input_tensor set data, tensor name: " << input_tensor->tensor_name()
                    << " tensor size: " << input_tensor->Size();
  }
  size_t layer_num = dynamic_session_->GetKernelNum();
  for (size_t index = 0; index < layer_num; index++) {
    auto ret = dynamic_session_->RunKernel(index, beforeCallBack, nullptr);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Run kernel failed.";
      return ret;
    }
  }
  return RET_OK;
}

int GPTQTransform::Transform() {
  // step1 extract weight data from func_graph, optimize weights memory
  if (FilterWeightNode(func_graph_, support_primitive_types_, &weights_) != RET_OK) {
    MS_LOG(ERROR) << "Filter weight node failed.";
    return RET_ERROR;
  }
  meta_graph_ = ConverterToMetaGraph::Build(param_, func_graph_);
  if (meta_graph_ == nullptr) {
    MS_LOG(ERROR) << "Convert to meta graph failed.";
    return RET_ERROR;
  }
  if (ExtractWeightParams(meta_graph_, &weights_) != RET_OK) {
    MS_LOG(ERROR) << "Extract weight params failed.";
    return RET_ERROR;
  }
  // step2 compile model
  std::set<std::string> weight_names = extract_keys<std::string, std::unique_ptr<WeightInfo>>(weights_);
  if (CompileModel(dynamic_session_, meta_graph_, weight_names) != RET_OK) {
    MS_LOG(ERROR) << "Compile model failed.";
    return RET_ERROR;
  }
  // step3 gptq quantize per layer
  if (RunKernel() != RET_OK) {
    MS_LOG(ERROR) << "RunKernel failed.";
    return RET_ERROR;
  }
  // step4 modify func_graph, weight info
  if (UpdateWeightNode(func_graph_, support_primitive_types_, weights_) != RET_OK) {
    MS_LOG(ERROR) << "Update weight node failed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant
