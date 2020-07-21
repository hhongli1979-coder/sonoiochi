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
#ifndef PREDICT_SRC_NPU_OP_COMMON_H_
#define PREDICT_SRC_NPU_OP_COMMON_H_

#include "graph/operator_reg.h"
#include "graph/graph.h"
#include "graph/model.h"
#include "graph/op/all_ops.h"
#include "graph/buffer.h"
#if USE_HIAI_DDK
#include "hiai_ir_build.h"
#endif

#include "csrc/op.h"

#include <assert.h>
#include <stdio.h>
#include "cinclude/ms_collection.h"
#include "cinclude/tensor.h"
#include "common_c/mslog.h"
#include <cinclude/errorcode.h>
#include <cmath>
#if !USE_HIAI_DDK
namespace ge {
using TensorPtr = Unique_ptr<ge::Tensor>;
}
#endif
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

int ConverterToNpuActMode(ActivationType type);

ge::Format ConverterToNpuFormat(Format format);

ge::DataType ConverterToNpuDataType(DataType dt);

template <typename T>
Unique_ptr<ge::op::Const> ConverterToVectorConst(Vector<T> data, Vector<int64_t> shape, DataType dt,
                                                      const String &name) {
  if (shape.empty()) {
    shape = {static_cast<int64_t>(data.size())};
  } else {
    int size = 1;
    for (auto i : shape) {
      size *= i;
    }
    if (size != data.size()) {
      return nullptr;
    }
  }

  auto weightConst = std::make_shared<ge::op::Const>(name);

  Unique_ptr<ge::Tensor> weightTensor = std::make_shared<ge::Tensor>();
  if (weightTensor == nullptr) {
    return nullptr;
  }
  ge::TensorDesc tensorDesc2(ge::Shape({shape}), ge::FORMAT_NCHW, ConverterToNpuDataType(dt));
  weightTensor->SetTensorDesc(tensorDesc2);

  weightTensor->SetData((uint8_t *)data.data(), data.size() * sizeof(T));
#if USE_HIAI_DDK
  weightConst->set_attr_value(weightTensor);
#else
  weightConst->set_attr_value(*weightTensor);
#endif
  return weightConst;
}

Unique_ptr<ge::Tensor> ConverterToNpuTensor(Tensor &src);

Unique_ptr<ge::op::Data> ConverterToNpuData(const Tensor &src, const String &dataName);

int ConverterToNpuEltwiseMode(EltwiseMode mode);
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_NPU_OP_COMMON_H_
