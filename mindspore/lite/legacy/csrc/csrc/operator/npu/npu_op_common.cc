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

#include "operator/npu/npu_op_common.h"

namespace mindspore {
namespace predict_c {
//    0 : sigmoid
//    1 : ReLU
//    2 : tanh
//    3 : clipped ReLU
//    4 : ELU
//    5 : LEAKY_RELU
//    6 : Abs
//    7 : relu1
//    8 : softsign
//    9 : softplus
//    10 : hardsigmoid
//    11 : threshold ReLU
//    12 : selu
//    13 : linear.
//    Defautl use ReLU: 1.

int ConverterToNpuActMode(ActivationType type) {
  switch (type) {
    case ActivationType_NO_ACTIVATION:
      return -1;
    case ActivationType_RELU:
      return 1;
    case ActivationType_SIGMOID:
      return 0;
    case ActivationType_RELU6:
      return 3;
    case ActivationType_ELU:
      return 4;
    case ActivationType_LEAKY_RELU:
      return 5;
    case ActivationType_ABS:
      return 6;
    case ActivationType_RELU1:
      return 7;
    case ActivationType_SOFTSIGN:
      return 8;
    case ActivationType_SOFTPLUS:
      return 9;
    case ActivationType_TANH:
      return 2;
    case ActivationType_HSIGMOID:
      return 10;
    case ActivationType_SELU:
      return 12;
    case ActivationType_THRESHOLDRELU:
      return 11;
    case ActivationType_LINEAR:
      return 13;
    default:
      return -1;
  }
}

//      mode  : 0:product,1:sum,2:max;default is CC_ELTWISE_SUM.
int ConverterToNpuEltwiseMode(EltwiseMode mode) {
  int npumode = 1;
  switch (mode) {
    case EltwiseMode_PROD:
      npumode = 0;
      break;
    case EltwiseMode_SUM:
      npumode = 1;
      break;
    case EltwiseMode_MAXIMUM:
      npumode = 2;
      break;
    default:
      break;
  }
  return npumode;
}
ge::Format ConverterToNpuFormat(Format format) {
  ge::Format geFormat;
  switch (format) {
    case Format_NCHW:
      geFormat = ge::FORMAT_NCHW;
      break;
    default:
      geFormat = ge::FORMAT_NCHW;
      break;
  }
  return geFormat;
}

ge::DataType ConverterToNpuDataType(DataType dt) {
  ge::DataType geDataType;
  switch (dt) {
    case DataType_DT_FLOAT:
      geDataType = ge::DT_FLOAT;
      break;
    case DataType_DT_FLOAT16:
      geDataType = ge::DT_FLOAT16;
      break;
    case DataType_DT_INT8:
      geDataType = ge::DT_INT8;
      break;
    case DataType_DT_UINT8:
      geDataType = ge::DT_UINT8;
      break;
    case DataType_DT_INT16:
      geDataType = ge::DT_INT16;
      break;
    case DataType_DT_INT32:
      geDataType = ge::DT_INT32;
      break;
    case DataType_DT_UINT32:
      geDataType = ge::DT_UINT32;
      break;
    default:
      geDataType = ge::DT_FLOAT;
      break;
  }
  return geDataType;
}

Unique_ptr<ge::Tensor> ConverterToNpuTensor(Tensor &src) {
  Unique_ptr<ge::Tensor> geTensor = std::make_shared<ge::Tensor>();
  if (geTensor == nullptr) {
    return geTensor;
  }
  ge::TensorDesc tensorDesc(ge::Shape({src.GetDims()}), ConverterToNpuFormat(src.GetFormat()),
                            ConverterToNpuDataType(src.GetDataType()));
  geTensor->SetTensorDesc(tensorDesc);
  if (src.GetData() != nullptr) {
    geTensor->SetData((uint8_t *)src.GetData(), src.GetElementSize() * sizeof(float));
  }

  return geTensor;
}

Unique_ptr<ge::op::Data> ConverterToNpuData(const Tensor &src, const String &dataName) {
  ge::TensorDesc tensorDesc(ge::Shape({src.GetDims()}), ConverterToNpuFormat(src.GetFormat()),
                            ConverterToNpuDataType(src.GetDataType()));
  Unique_ptr<ge::op::Data> data = std::make_shared<ge::op::Data>(dataName);
  data->update_input_desc_x(tensorDesc);
  return data;
}
}  // namespace predict_c
}  // namespace mindspore
