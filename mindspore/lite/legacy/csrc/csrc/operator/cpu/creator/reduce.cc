/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include <type_traits>
#include "reduce.h"
#include "csrc/op_registry.h"
#include "common_c/utils.h"

namespace mindspore {
namespace predict_c {
template <typename T>
OpReduce<T>::OpReduce(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpReduce");
  auto reduceParam = opDef.attr_as_Reduce();
  MS_ASSERT(reduceParam != nullptr);

  keepDims = reduceParam->keepDims();
  auto axisVector = reduceParam->axis();
  for (auto iter = axisVector->begin(); iter != axisVector->end(); iter++) {
    axes.emplace_back(*iter);
  }
  reduceMode = reduceParam->mode();
}

template <typename T>
int OpReduce<T>::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != KReduceInputNum) {
    MS_LOGE("OpReduce should has %d inputs, actual : %zu", KReduceInputNum, inputs.size());
    return RET_ERROR;
  }
  auto &inTensor = inputs.at(0);
  MS_ASSERT(inTensor != nullptr);
  auto &outTensor = outputs.at(0);
  MS_ASSERT(outTensor != nullptr);

  auto inShape = inTensor->GetDims();
  Vector<int64_t> outShape;
  for (size_t i = 0; i < inShape.size(); i++) {

    bool isContain = false;
    for(size_t pos = 0 ; pos < axes.size(); pos++){
      if(axes[pos] == i){
        isContain = true;
        break;
      }
    }
    if (isContain) {
      if (keepDims) {
        outShape.push_back(1);
      }
    } else {
      outShape.push_back(inShape[i]);
    }
  }
  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDims(std::move(outShape));
  return RET_OK;
}

template <typename T>
T ReduceUtils(const Vector<mindspore::predict_c::Tensor *> &inputs) {
  auto elementSize = inputs[0]->GetElementSize();
  T sum = 0;
  auto inputPtr = (T *)inputs[0]->GetData();
  for (auto i = 0; i < elementSize; i++) {
    sum += inputPtr[i];
  }
  return sum;
}

template <typename T>
Tensor *OpReduce<T>::ReduceByAxisUnit(T *inputPtr, Vector<int64_t> &inputDims, int nDim, int axis) {
  auto tmpDims = inputDims;
  for (auto index = 0; index < tmpDims.size(); index++) {
    if (index == axis) {
      tmpDims.at(index) = 1;
    }
  }

  DataType dataType = DataType_DT_UNDEFINED;
  if (std::is_same<T, float>::value) {
    dataType = DataType_DT_FLOAT;
  } else if (std::is_same<T, uint8_t>::value) {
    dataType = DataType_DT_UINT8;
  }

  Tensor* tmpOutBuffer = new Tensor(dataType, tmpDims, Format_NCHW);
  tmpOutBuffer->MallocData();
  auto tmpOutBufferPtr = static_cast<T *>(tmpOutBuffer->GetData());
  (void)memset(tmpOutBufferPtr, 0, tmpOutBuffer->GetDataSize());

  // calculate outer size
  int outerSize = 1;
  for (int i = axis - 1; i >= 0; i--) {
    outerSize *= inputDims.at(i);
  }

  // calculate inner size
  int innerSize = 1;
  for (int i = axis + 1; i < nDim; i++) {
    innerSize *= inputDims.at(i);
  }

  // for loops
  // todo can do parallel
  for (auto j = 0; j < outerSize; j++) {
    for (auto k = 0; k < innerSize; k++) {
      T reduceResult = 0;
      if (reduceMode == ReduceMode_ReduceProd) reduceResult = 1;
      if (reduceMode == ReduceMode_ReduceMax || reduceMode == ReduceMode_ReduceMin)
        reduceResult = (inputPtr + j * inputDims.at(axis) * innerSize + k)[0];
      for (auto i = 0; i < inputDims.at(axis); i++) {
        auto inputZ = inputPtr + j * inputDims.at(axis) * innerSize + innerSize * i + k;
        if (reduceMode == ReduceMode_ReduceSum || reduceMode == ReduceMode_ReduceMean) {
          reduceResult += inputZ[0];
        } else if (reduceMode == ReduceMode_ReduceMax) {
          reduceResult = reduceResult > inputZ[0] ? reduceResult : inputZ[0];
        } else if (reduceMode == ReduceMode_ReduceMin) {
          reduceResult = reduceResult < inputZ[0] ? reduceResult : inputZ[0];
        } else if (reduceMode == ReduceMode_ReduceProd) {
          reduceResult *= inputZ[0];
        }
      }
      if (reduceMode == ReduceMode_ReduceMean) {
        reduceResult /= inputDims.at(axis);
      }
      auto tmpZ = tmpOutBufferPtr + j * innerSize + k;
      tmpZ[0] = reduceResult;
    }
  }

  // Update new input dims
  for (auto index = 0; index < inputDims.size(); index++) {
    if (index == axis) {
      inputDims.at(index) = 1;
    }
  }

  return tmpOutBuffer;
}

template <typename T>
void OpReduce<T>::ReduceMean(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // reduce all dimensions if axis is none
  if (axes.empty()) {
    T sum = ReduceUtils<T>(inputs);
    auto elementSize = inputs[0]->GetElementSize();
    ((T *)outputs[0]->GetData())[0] = sum / elementSize;
  } else {
    // reduce selected axes respectively
    ReduceByAxis(inputs, outputs);
  }
}

template <typename T>
void OpReduce<T>::ReduceSum(const Vector<mindspore::predict_c::Tensor *> &inputs,
                            const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // reduce all dimensions if axis is none
  if (axes.empty()) {
    T sum = ReduceUtils<T>(inputs);
    ((T *)outputs[0]->GetData())[0] = sum;
  } else {
    // reduce selected axes respectively
    ReduceByAxis(inputs, outputs);
  }
}

template <typename T>
void OpReduce<T>::ReduceProd(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // reduce all dimensions if axis is none
  if (axes.empty()) {
    auto elementSize = inputs[0]->GetElementSize();
    T prod = 1;
    auto inputPtr = (T *)inputs[0]->GetData();
    for (auto i = 0; i < elementSize; i++) {
      prod *= inputPtr[i];
    }
    ((T *)outputs[0]->GetData())[0] = prod;
  } else {
    // reduce selected axes respectively
    ReduceByAxis(inputs, outputs);
  }
}

template <typename T>
void OpReduce<T>::ReduceMax(const Vector<mindspore::predict_c::Tensor *> &inputs,
                            const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // reduce all dimensions if axis is none
  if (axes.empty()) {
    auto inputPtr = static_cast<T *>(inputs.at(0)->GetData());
    T maxElement = *(std::max_element(inputPtr, inputPtr + inputs.at(0)->GetElementSize()));
    ((T *)outputs[0]->GetData())[0] = maxElement;
  } else {
    // reduce selected axes respectively
    ReduceByAxis(inputs, outputs);
  }
}

template <typename T>
void OpReduce<T>::ReduceMin(const Vector<mindspore::predict_c::Tensor *> &inputs,
                            const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // reduce all dimensions if axis is none
  if (axes.empty()) {
    auto inputPtr = static_cast<T *>(inputs.at(0)->GetData());
    T minElement = *(std::min_element(inputPtr, inputPtr + inputs.at(0)->GetElementSize()));
    ((T *)outputs[0]->GetData())[0] = minElement;
  } else {
    // reduce selected axes respectively
    ReduceByAxis(inputs, outputs);
  }
}

template <typename T>
void OpReduce<T>::ReduceByAxis(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto inputPtr = static_cast<T *>(inputs.at(0)->GetData());
  auto outputPtr = static_cast<T *>(outputs.at(0)->GetData());
  auto inputDims = inputs.at(0)->GetDims();
  int nDim = inputs.at(0)->GetNDim();

  Tensor* tmpOutBuffer = nullptr;

  for (size_t i = 0; i < axes.size(); i++) {
    int32_t axis = axes[i];
    tmpOutBuffer = ReduceByAxisUnit(inputPtr, inputDims, nDim, axis);
    inputPtr = static_cast<T *>(tmpOutBuffer->GetData());
  }  // axes-loop

  int shapeSize = 1;
  for (int i = 0; i < inputDims.size(); i++) {
    shapeSize *= inputDims[i];
  }

  (void)memcpy(outputPtr, inputPtr, shapeSize * sizeof(T));

  delete tmpOutBuffer;
}

int PreExecute(const Vector<mindspore::predict_c::Tensor *> &inputs,
               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  //sunset
  assert(0);
  return RET_OK;
}

template <typename T>
int OpReduce<T>::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs) {
  // number of reduce dims can not be greater than input dims
  MS_ASSERT(axes.size() <= inputs[0]->GetNDim());

  auto ret = PreExecute(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("PreExecute failed.");
  }

  // Only support Nchw/Nhwc format
  switch (reduceMode) {
    case ReduceMode_ReduceMean:
      ReduceMean(inputs, outputs);
      break;
    case ReduceMode_ReduceSum:
      ReduceSum(inputs, outputs);
      break;
    case ReduceMode_ReduceSumSquare:
    case ReduceMode_ReduceMax:
      ReduceMax(inputs, outputs);
      break;
    case ReduceMode_ReduceMin:
      ReduceMin(inputs, outputs);
      break;
    case ReduceMode_ReduceProd:
      ReduceProd(inputs, outputs);
      break;
    default:
      MS_LOGE("Not support this kind of reduce mode.")
      return RET_ERROR;
  }

  return RET_OK;
}

template <typename T>
OpReduce<T> *CreateReduce(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpReduce<T>> op(new (std::nothrow) OpReduce<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create OpReduce Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("OpReduce InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("OpReduce init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *ReduceCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  DataType dataType = inputs.at(0)->GetDataType();
  switch (dataType) {
    case DataType_DT_FLOAT: {
      return CreateReduce<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT8: {
      return CreateReduce<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    default:
      MS_LOGE("Not support this data type %d now", dataType);
      return nullptr;
  }
}

REG_OP(kCPU, OpT_Reduce, ReduceCreate)
}  // namespace predict_c
}  // namespace mindspore
