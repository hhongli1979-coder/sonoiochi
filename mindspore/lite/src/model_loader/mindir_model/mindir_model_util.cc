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

#include "model_loader/mindir_model/mindir_model_util.h"
#include "ir/tensor.h"
#include "ir/value.h"
#include "include/errorcode.h"
#include "nnacl/op_base.h"

namespace mindspore::infer::mindir {

static mindspore::HashMap<int, TypeId> kDefaultValueSwitchMap{
  {mind_ir::TensorProto_DataType_BOOL, kNumberTypeBool},
  {mind_ir::TensorProto_DataType_INT8, kNumberTypeInt8},
  {mind_ir::TensorProto_DataType_INT16, kNumberTypeInt16},
  {mind_ir::TensorProto_DataType_INT32, kNumberTypeInt32},
  {mind_ir::TensorProto_DataType_INT64, kNumberTypeInt64},
  {mind_ir::TensorProto_DataType_UINT8, kNumberTypeUInt8},
  {mind_ir::TensorProto_DataType_UINT16, kNumberTypeUInt16},
  {mind_ir::TensorProto_DataType_UINT32, kNumberTypeUInt32},
  {mind_ir::TensorProto_DataType_UINT64, kNumberTypeUInt64},
  {mind_ir::TensorProto_DataType_FLOAT16, kNumberTypeFloat16},
  {mind_ir::TensorProto_DataType_FLOAT, kNumberTypeFloat32},
  {mind_ir::TensorProto_DataType_FLOAT64, kNumberTypeFloat64},
  {mind_ir::TensorProto_DataType_DOUBLE, kNumberTypeFloat64},
  {mind_ir::TensorProto_DataType_STRING, kObjectTypeString},
  {mind_ir::TensorProto_DataType_COMPLEX64, kNumberTypeComplex64},
  {mind_ir::TensorProto_DataType_COMPLEX128, kNumberTypeComplex128}};

#define PARSE_SCALAR_ATTRIBUTE_CASE(proto_type, src_type, dst_type, attr_proto, proto_field) \
  case proto_type: {                                                                         \
    auto value = static_cast<src_type>(attr_proto.proto_field());                            \
    return MakeValue<dst_type>(value);                                                       \
  }

// static mindspore::lite::LiteModel *MindirModelUtil::ConvertToLiteModel(std::shared_ptr<MindirModel> mindir_model) {
//     mindspore::lite::LiteModel *lite_model = new LiteModel(mindir_model->model_path_);

//     // convert model attribute
//     lite_model->name_ = mindir_model->name_;
//     lite_model->version_ = mindir_model->version_;
//     lite_model->input_indices_ = mindir_model->input_indices_;
//     lite_model->output_indices_ = mindir_model->output_indices_;
//     lite_model->all_nodes_ = mindir_model->all_nodes_;
//     lite_model->buf = mindir_model->buf;
//     lite_model->buf_size_ = mindir_model->buf_size_;
//     lite_model->sub_graphs_ = mindir_model->sub_graphs_;

//     // convert tensor
//     flatbuffers::FlatBufferBuilder *fbb = new flatbuffers::FlatBufferBuilder();
//     if (lite_model->GetSchemaTensorsBuilder() != nullptr) {
//         delete lite_model->GetSchemaTensorsBuilder();
//     }
//     lite_model->SetSchemaTensorsBuilder(fbb);
//     std::vector<flatbuffers::Offset<mindspore::schema::Tensor> schema_tensors_offset_vec;
//     for (int i = 0; i < mindir_model->all_mindir_tensors_; i++) {
//         auto mindir_tensor = mindir_model->all_mindir_tensors_[i];
//         auto node_type = NodeType_ValueNode;
//         auto data_type = ProtoTypeToTypeId(mindir_tensor.data_type());
//         auto dims = mindir_tensor.dims();
//         auto format = mindspore::schema::Format_NCHW;
//         auto ref_count = 0;
//         auto offset = 0;
//         auto data = mindir_tensor.raw_data();
//         auto quantParams = nullptr;
//         auto quantClusters = nullptr;
//         auto name = mindir_tensor.name().c_str();
//         auto enable_huffman_code = false;
//         auto weight_quant_compress_type = mindspore::schema::WeightQunatCompressType_NONE;
//         auto external_data = nullptr;      // TODO: convert proto external data to schema data
//         auto schema_tensor_offset = TensorBuilder::CreateTensorDirect(*fbb, node_type, data_type, dims, format,
//         ref_count, offset, data, quantParams, quantClusters, name, enable_huffman_code, weight_quant_compress_type,
//         external_data); schema_tensors_offset_vec.push_back(schema_tensor_offset);
//     }
//     fbb->CreateVector(schema_tensors_offset_vec);
//     auto schema_tensors =
//     (flatbuffers::GetRoot<flatbuffers::Vector<flatbuffers::Offset<mindspore::schema::Tensor>>(fbb->GetBufferPointer()));
//     auto tensor_count = schema_tensors->size();
//     for (uint32_t i = 0; i < tensor_count; ++i) {
//       auto *tensor = schema_tensors->template GetAs<schema::Tensor>(i);
//       MS_CHECK_TRUE_RET(tensor->format() >= schema::Format_MIN && tensor->format() <= schema::Format_MAX, false);
//       if (tensor == nullptr) {
//         MS_LOG(ERROR) << i << "the tensor in metagraph is nullptr";
//         return false;
//       }
//       lite_model->all_tensors_.push_back(const_cast<mindspore::schema::Tensor *>(tensor));
//     }
// }

mindspore::ValuePtr MindirModelUtil::MakeValueFromAttribute(const mind_ir::AttributeProto &attr_proto) {
  switch (attr_proto.type()) {
    case mind_ir::AttributeProto_AttributeType_TENSORS: {
      // embed tensor attribute
      return MindirModelUtil::MakeValueFromTensorOrTypeAttribute(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_TUPLE:
    case mind_ir::AttributeProto_AttributeType_LIST: {
      // list attribute
      return MindirModelUtil::MakeValueFromListAttribute(attr_proto);
    }
    default: {
      // base scalar attribute
      return MindirModelUtil::MakeValueFromScalarAttribute(attr_proto);
    }
  }
}

mindspore::ValuePtr MindirModelUtil::MakeValueFromTensorOrTypeAttribute(const mind_ir::AttributeProto &attr_proto) {
  auto tensor_proto = attr_proto.tensors(0);
  if (tensor_proto.has_raw_data()) {
    // For real tensor
    return MindirModelUtil::MakeValueFromTensorAttribute(tensor_proto);
  } else {
    // for data type
    const int attr_tensor_type = tensor_proto.data_type();
    auto iter = kDefaultValueSwitchMap.find(attr_tensor_type);
    MS_CHECK_TRUE_MSG(iter == kDefaultValueSwitchMap.end(), nullptr,
                      "MindirModelUtil: Generate value ptr failed, cannot find attr tensor type " << attr_tensor_type);
    return TypeIdToType(iter->second);
  }
}

mindspore::ValuePtr MindirModelUtil::MakeValueFromTensorAttribute(const mind_ir::TensorProto &tensor_proto,
                                                                  bool need_load_data) {
  ShapeVector shape;
  auto attr_tensor_type = tensor_proto.data_type();
  for (int i = 0; i < tensor_proto.dims_size(); i++) {
    shape.push_back(tensor_proto.dims(i));
  }
  tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(kDefaultValueSwitchMap[attr_tensor_type], shape);

  MS_EXCEPTION_IF_NULL(tensor);
  const std::string &tensor_buf = tensor_proto.raw_data();
  if (tensor_proto.has_raw_data()) {
    auto *tensor_data_buf = reinterpret_cast<uint8_t *>(tensor->data_c());
    auto ret = memcpy_s(tensor_data_buf, tensor->data().nbytes(), tensor_buf.data(), tensor_buf.size());
    MS_CHECK_TRUE_MSG(
      ret != mindspore::lite::RET_OK, nullptr,
      "MindirModelUtil: Generate tensor ptr from tensor proto failed, failed to get tensor from tensor proto.");
  } else {
    MS_CHECK_TRUE_MSG(
      need_load_data, nullptr,
      "MindirModelUtil: Generate tensor ptr from tensor proto failed, failed to get tensor from tensor proto.");
  }
  return tensor;
}

mindspore::ValuePtr MindirModelUtil::MakeValueFromListAttribute(const mind_ir::AttributeProto &attr_proto) {
  std::vector<mindspore::ValuePtr> vec;
  for (int i = 0; i < attr_proto.values_size(); i++) {
    mind_ir::AttributeProto elem_attr_proto = attr_proto.values(i);
    mindspore::ValuePtr value_ptr = MindirModelUtil::MakeValueFromAttribute(elem_attr_proto);
    vec.emplace_back(value_ptr);
  }
  auto type = attr_proto.type();
  mindspore::ValuePtr value_sequence;
  switch (type) {
    case mind_ir::AttributeProto_AttributeType_TUPLE: {
      return std::make_shared<mindspore::ValueTuple>(vec);
    }
    case mind_ir::AttributeProto_AttributeType_LIST: {
      return std::make_shared<mindspore::ValueList>(vec);
    }
    default: {
      MS_LOG(ERROR)
        << "MindirModelUtil: Obtain value in sequence form failed, the attribute type should be tuple or list";
      return nullptr;
    }
  }
}

mindspore::ValuePtr MindirModelUtil::MakeValueFromScalarAttribute(const mind_ir::AttributeProto &attr_proto) {
  auto attr_proto_type = static_cast<int>(attr_proto.type());
  switch (attr_proto_type) {
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_STRING, string, string, attr_proto, s)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_INT8, int8_t, int8_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_INT16, int16_t, int16_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_INT32, int32_t, int32_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_INT64, int64_t, int64_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_UINT8, uint8_t, uint8_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_UINT16, uint16_t, uint16_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_UINT32, uint32_t, uint32_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_UINT64, uint64_t, uint64_t, attr_proto, i)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_FLOAT, float, float, attr_proto, f)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_DOUBLE, double, double, attr_proto, d)
    PARSE_SCALAR_ATTRIBUTE_CASE(mind_ir::AttributeProto_AttributeType_BOOL, int32_t, bool, attr_proto, i)
    default: {
      MS_LOG(ERROR) << "MindirModelUtil: Obtain cnode attr in single scalar form failed, attr type " << attr_proto_type
                    << " is xinot supported ";
      return nullptr;
    }
  }
}

mindspore::TypeId MindirModelUtil::ProtoTypeToTypeId(int32_t proto_type) {
  auto it = kDefaultValueSwitchMap.find(proto_type);
  if (it == kDefaultValueSwitchMap.end()) {
    return kTypeUnknown;
  }
  return it->second;
}

}  // namespace mindspore::infer::mindir