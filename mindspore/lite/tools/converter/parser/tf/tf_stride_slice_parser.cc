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
#include "tools/converter/parser/tf/tf_stride_slice_parser.h"
#include <string>
#include <memory>
#include <map>
#include <vector>
#include "tools/converter/parser/tf/tf_node_parser_registry.h"
#include "c_ops/strided_slice.h"

namespace mindspore {
namespace lite {

mindspore::PrimitiveC *TFStrideSliceParser::ParseMS(const tensorflow::NodeDef &tf_op,
                                                    const std::map<string, const tensorflow::NodeDef *> &tf_node_map,
                                                    PrimitiveC **primitiveC, std::vector<std::string> *inputs,
                                                    int *output_size) {
  auto primitive_c = new (std::nothrow) mindspore::StridedSlice;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new StridedSlice failed";
    return nullptr;
  }

  tensorflow::AttrValue attr_value;
  if (!TensorFlowUtils::FindAttrValue(tf_op, "begin_mask", &attr_value)) {
    MS_LOG(ERROR) << "The begin_mask attr should be specified";
    return nullptr;
  }
  primitive_c->set_begin_mask(attr_value.i());

  if (!TensorFlowUtils::FindAttrValue(tf_op, "end_mask", &attr_value)) {
    MS_LOG(ERROR) << "The end_mask attr should be specified";
    return nullptr;
  }
  primitive_c->set_end_mask(attr_value.i());

  if (!TensorFlowUtils::FindAttrValue(tf_op, "ellipsis_mask", &attr_value)) {
    MS_LOG(ERROR) << "The ellipsis_mask attr should be specified";
    return nullptr;
  }
  primitive_c->set_ellipsis_mask(attr_value.i());

  if (!TensorFlowUtils::FindAttrValue(tf_op, "new_axis_mask", &attr_value)) {
    MS_LOG(ERROR) << "The new_axis_mask attr should be specified";
    return nullptr;
  }
  primitive_c->set_new_axis_mask(attr_value.i());

  if (!TensorFlowUtils::FindAttrValue(tf_op, "shrink_axis_mask", &attr_value)) {
    MS_LOG(ERROR) << "The shrink_axis_mask attr should be specified";
    return nullptr;
  }
  primitive_c->set_shrink_axis_mask(attr_value.i());

<<<<<<< HEAD
  // begin
  auto begin_node = GetConstInputNode(tf_node_map, tf_op.input(1));
  if (begin_node == nullptr) {
    MS_LOG(ERROR) << "Find StridedSlice input begin failed";
    return RET_ERROR;
  }
  if (!TensorFlowUtils::FindAttrValue(*begin_node, "value", &attr_value)) {
    MS_LOG(ERROR) << "The value attr should be specified";
    return RET_ERROR;
  }
  auto tensor_proto = attr_value.tensor();
  if (tensor_proto.int_val_size() > 0) {
    for (int i = 0; i < tensor_proto.int_val_size(); ++i) {
      attr->begin.push_back(tensor_proto.int_val(i));
    }
  } else {
    auto data_num = tensor_proto.tensor_content().size() / sizeof(int32_t);
    auto data = reinterpret_cast<const int32_t *>(tensor_proto.tensor_content().data());
    for (size_t i = 0; i < data_num; ++i) {
      attr->begin.push_back(data[i]);
    }
  }

  // end
  auto end_node = GetConstInputNode(tf_node_map, tf_op.input(2));
  if (end_node == nullptr) {
    MS_LOG(ERROR) << "Find StridedSlice input end failed";
    return RET_ERROR;
  }
  if (!TensorFlowUtils::FindAttrValue(*end_node, "value", &attr_value)) {
    MS_LOG(ERROR) << "The value attr should be specified";
    return RET_ERROR;
  }
  tensor_proto = attr_value.tensor();
  if (tensor_proto.int_val_size() > 0) {
    for (int i = 0; i < tensor_proto.int_val_size(); ++i) {
      attr->end.push_back(tensor_proto.int_val(i));
    }
  } else {
    auto data_num = tensor_proto.tensor_content().size() / sizeof(int32_t);
    auto data = reinterpret_cast<const int32_t *>(tensor_proto.tensor_content().data());
    for (size_t i = 0; i < data_num; ++i) {
      attr->end.push_back(data[i]);
    }
  }

  // strides
  auto stride_node = GetConstInputNode(tf_node_map, tf_op.input(3));
  if (stride_node == nullptr) {
    MS_LOG(ERROR) << "Find StridedSlice input strides failed";
    return RET_ERROR;
  }
  if (!TensorFlowUtils::FindAttrValue(*stride_node, "value", &attr_value)) {
    MS_LOG(ERROR) << "The value attr should be specified";
    return RET_ERROR;
  }
  tensor_proto = attr_value.tensor();
  if (tensor_proto.int_val_size() > 0) {
    for (int i = 0; i < tensor_proto.int_val_size(); ++i) {
      attr->stride.push_back(tensor_proto.int_val(i));
    }
  } else {
    auto data_num = tensor_proto.tensor_content().size() / sizeof(int32_t);
    auto data = reinterpret_cast<const int32_t *>(tensor_proto.tensor_content().data());
    for (size_t i = 0; i < data_num; ++i) {
      attr->stride.push_back(data[i]);
    }
  }

  primitive->value.type = schema::PrimitiveType_StridedSlice;
  primitive->value.value = attr.release();
  *primitiveC = PrimitiveC::Create(primitive.release());
  if (*primitiveC == nullptr) {
    MS_LOG(ERROR) << "primitiveC is nullptr";
    return RET_ERROR;
=======
  *output_size = 1;
  if (AddOpInput(tf_op, 0, inputs) != RET_OK) {
    MS_LOG(ERROR) << "add op input failed";
    return nullptr;
>>>>>>> 25a9002ca... IR unify| commits merge to one
  }

  return primitive_c;
}

TFNodeRegistrar g_tfStrideSliceParser("StridedSlice", new TFStrideSliceParser());
}  // namespace lite
}  // namespace mindspore
