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

#include <map>
#include "tools/lite/converter/parser/tflite/tflite_util.h"

using namespace std;

namespace mindspore {
namespace lite {
std::map<tflite::ActivationFunctionType, ActivationType> tfMsActivationFunctionMap{
  {tflite::ActivationFunctionType_NONE, ActivationType_NO_ACTIVATION},
  {tflite::ActivationFunctionType_RELU, ActivationType_RELU},
  {tflite::ActivationFunctionType_RELU6, ActivationType_RELU6},
};

ActivationType GetActivationFunctionType(tflite::ActivationFunctionType tfliteAFType) {
  return tfMsActivationFunctionMap.at(tfliteAFType);
}

std::map<tflite::BuiltinOperator, std::string> tfMsOpTypeMap{
  {tflite::BuiltinOperator_CONV_2D, "Conv2D"},
  {tflite::BuiltinOperator_DEPTHWISE_CONV_2D, "DepthwiseConv2D"},
  {tflite::BuiltinOperator_AVERAGE_POOL_2D, "MeanPooling"},
  {tflite::BuiltinOperator_MAX_POOL_2D, "MaxPooling"},
  {tflite::BuiltinOperator_ADD, "Add"},
  {tflite::BuiltinOperator_CONCATENATION, "Concat"},
  {tflite::BuiltinOperator_RESIZE_BILINEAR, "ResizeBilinear"},
  {tflite::BuiltinOperator_RESHAPE, "Reshape"},
  {tflite::BuiltinOperator_LOGISTIC, "Logistic"},
};

std::string GetMSOpType(tflite::BuiltinOperator tfliteOpType) {
  auto iter = tfMsOpTypeMap.find(tfliteOpType);
  if (iter == tfMsOpTypeMap.end()) {
    return "unsupported_op_type";
  }
  return iter->second;
}

std::map<int, mindspore::predict::DataType> type_map = {
  {tflite::TensorType_FLOAT32, mindspore::predict::DataType_DT_FLOAT},
  {tflite::TensorType_FLOAT16, mindspore::predict::DataType_DT_FLOAT16},
  {tflite::TensorType_INT32, mindspore::predict::DataType_DT_INT32},
  {tflite::TensorType_UINT8, mindspore::predict::DataType_DT_UINT8},
  {tflite::TensorType_INT16, mindspore::predict::DataType_DT_INT16},
};

mindspore::predict::DataType GetTfliteDataType(const tflite::TensorType &tflite_data_type) {
  auto iter = type_map.find(tflite_data_type);
  if (iter == type_map.end()) {
    return DataType_DT_UNDEFINED;
  }
  return iter->second;
}

PadMode GetPadMode(tflite::Padding tflite_padmode) {
  if (tflite_padmode == tflite::Padding_SAME) {
    return predict::PadMode_SAME;
  } else if (tflite_padmode == tflite::Padding_VALID) {
    return predict::PadMode_VALID;
  } else {
    return predict::PadMode_NOTSET;
  }
}

size_t GetDataTypeSize(const mindspore::predict::DataType &data_type) {
  switch (data_type) {
    case mindspore::predict::DataType_DT_FLOAT:
      return sizeof(float);
    case mindspore::predict::DataType_DT_FLOAT16:
      return sizeof(float) >> 1;
    case mindspore::predict::DataType_DT_INT8:
      return sizeof(int8_t);
    case mindspore::predict::DataType_DT_INT32:
      return sizeof(int);
    case mindspore::predict::DataType_DT_UINT8:
      return sizeof(uint8_t);
    case mindspore::predict::DataType_DT_UINT32:
      return sizeof(uint32_t);
    default:
      //MS_LOGE("unsupport datatype");
  }
}
}  // namespace lite
}  // namespace mindspore
