/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include <memory>

#include "model_loader/mindir_model/mindir_model_convertor.h"
#include "model_loader/mindir_model/mindir_model_util.h"

namespace mindspore::infer::mindir {
mindspore::lite::LiteModel *MindirModelConvertor::ConvertLiteModel(const std::shared_ptr<MindirModel> &mindir_model) {
  mindspore::lite::LiteModel *lite_model = new mindspore::lite::LiteModel(mindir_model->GetModelPath());

  // convert model attribute
  lite_model->name_ = mindir_model->name_;
  lite_model->version_ = mindir_model->version_;
  lite_model->input_indices_ = mindir_model->input_indices_;
  lite_model->output_indices_ = mindir_model->output_indices_;
  lite_model->all_nodes_ = mindir_model->all_nodes_;
  lite_model->buf = mindir_model->buf;
  lite_model->buf_size_ = mindir_model->buf_size_;
  lite_model->sub_graphs_ = mindir_model->sub_graphs_;

  // convert tensor
  flatbuffers::FlatBufferBuilder *fbb = new flatbuffers::FlatBufferBuilder();
  if (lite_model->GetSchemaTensorsBuilder() != nullptr) {
    delete lite_model->GetSchemaTensorsBuilder();
  }
  lite_model->SetSchemaTensorsBuilder(fbb);
  std::vector<flatbuffers::Offset<mindspore::schema::Tensor>> schema_tensors_offset_vec;
  for (size_t i = 0; i < mindir_model->all_mindir_tensors_.size(); i++) {
    auto mindir_tensor = mindir_model->all_mindir_tensors_[i].tensor_proto();
    auto node_type = mindspore::lite::NodeType_ValueNode;
    auto data_type = MindirModelUtil::ProtoTypeToTypeId(mindir_tensor.data_type());
    std::vector<int32_t> dims;
    for (int j = 0; j < mindir_tensor.dims_size(); j++) {
      dims.push_back(mindir_tensor.dims(j));
    }
    auto format = mindspore::schema::Format_NCHW;
    auto ref_count = 0;
    auto offset = 0;
    std::vector<uint8_t> data_vec;
    for (size_t j = 0; j < mindir_tensor.raw_data().size(); j++) {
      data_vec.push_back(mindir_tensor.raw_data().c_str()[j]);
    }
    std::vector<flatbuffers::Offset<mindspore::schema::QuantParam>> *quantParams = nullptr;
    std::vector<float> *quantClusters = nullptr;
    auto name = mindir_tensor.name().c_str();
    auto enable_huffman_code = false;
    auto weight_quant_compress_type = mindspore::schema::WeightQunatCompressType_NONE;
    // TODO(liulili): convert proto external data to schema data
    const std::vector<flatbuffers::Offset<mindspore::schema::ExternalData>> *external_data = nullptr;
    auto schema_tensor_offset = mindspore::schema::CreateTensorDirect(
      *fbb, node_type, data_type, &dims, format, ref_count, offset, &data_vec, quantParams, quantClusters, name,
      enable_huffman_code, weight_quant_compress_type, external_data);
    schema_tensors_offset_vec.push_back(schema_tensor_offset);
  }
  fbb->CreateVector(schema_tensors_offset_vec);
  auto schema_tensors = (flatbuffers::GetRoot<flatbuffers::Vector<flatbuffers::Offset<mindspore::schema::Tensor>>>(
    fbb->GetBufferPointer()));
  auto tensor_count = schema_tensors->size();
  for (uint32_t i = 0; i < tensor_count; ++i) {
    auto *tensor = schema_tensors->template GetAs<schema::Tensor>(i);
    MS_CHECK_TRUE_RET(tensor->format() >= schema::Format_MIN && tensor->format() <= schema::Format_MAX, nullptr);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << i << "the tensor in metagraph is nullptr";
      return nullptr;
    }
    lite_model->all_tensors_.push_back(const_cast<mindspore::schema::Tensor *>(tensor));
  }

  return lite_model;
}
}  // namespace mindspore::infer::mindir
