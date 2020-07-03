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

#include "sparse_to_dense_fp32.h"
#include <src/op_common.h>
#include <src/operator/cpu/common/op_func_comm.h>

using namespace std;
namespace mindspore {
namespace predict_c {
constexpr int kIndicesTensor = 0;
constexpr int kOutputShapeTensor = 1;
constexpr int kValueInputTensor = 2;
constexpr int kDefaultValueTensor = 3;
constexpr int kOutputTensor = 0;

constexpr int kMaxDimensions = 4;

STATUS GetIndicesVector(const Tensor *indices, const int numIndices, Vector<Vector<int32_t>> *indicesVector) {
  // Note because TfLite will reverse the dimensions, so pad zeros upfront.
  switch (indices->GetNDim()) {
    case 0:
    case 1: {
      const auto indices_data = (int32_t *)indices->GetData();
      for (int i = 0; i < numIndices; ++i) {
        Vector<int32_t> index({0, 0, 0, indices_data[i]});
        indicesVector->push_back(index);
      }
      break;
    }
    case 2: {
      const int64_t true_dimensions = indices->GetDims()[1];
      MS_ASSERT(true_dimensions <= kMaxDimensions);

      for (int i = 0; i < numIndices; ++i) {
        Vector<int32_t> index;
        index.reserve(kMaxDimensions);
        // Fill the index with 1 up to kMaxDimensions - true_dimensions to
        // satisfy the needs for 4-dimension index.
        for (int j = 0; j < kMaxDimensions - true_dimensions; ++j) {
          index.push_back(0);
        }
        for (int j = 0; j < true_dimensions; ++j) {
          index.push_back(((int32_t *)indices->GetData())[i * true_dimensions + j]);
        }

        indicesVector->push_back(index);
      }
      break;
    }
    default:
      MS_LOGE("Indices dimensions problem, got %d dimensions", indices->GetNDim());
      return RET_ERROR;
  }
  return RET_OK;
}

int SparseToDenseFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  const Tensor *indices = inputs[kIndicesTensor];
  const Tensor *valuesTensor = inputs[kValueInputTensor];
  const float *values = (float *)valuesTensor->GetData();
  const auto defaultValue = ((float *)inputs[kDefaultValueTensor]->GetData())[0];
  Tensor *output = outputs[kOutputTensor];
  output->MallocData();
  const auto dims = output->GetDims();

  const int64_t numIndices = indices->GetDims()[0];
  const bool valueIsScalar = valuesTensor->GetElementSize() == 1;
  Vector<Vector<int32_t>> indicesVector;
  indicesVector.reserve(numIndices);
  auto status = GetIndicesVector(indices, numIndices, &indicesVector);
  if (status != RET_OK) {
    MS_LOGE("Get indices Vector fail.");
    return status;
  }

  MS_ASSERT(output->GetNDim() <= 4);
  const int64_t valueCount = indicesVector.size();

  auto outputData = (float *)output->GetData();
  for (int i = 0; i < output->GetElementSize(); i++) {
    outputData[i] = defaultValue;
  }

  if (valueIsScalar) {
    for (int i = 0; i < valueCount; i++) {
      const Vector<int32_t > &index = indicesVector[i];
      const float value = values[0];
      auto offset = dims[2]*dims[1]*dims[0]*index[0] + dims[1]*dims[0]*index[1] + dims[0]*index[2] + index[3];
      outputData[offset] = value;
    }
    return RET_OK;
  }

  for (int i = 0; i < valueCount; i++) {
    const Vector<int32_t > &index = indicesVector[i];
    const float value = values[i];
    auto offset = dims[2]*dims[1]*dims[0]*index[3] + dims[1]*dims[0]*index[2] + dims[0]*index[1] + index[0];
    outputData[offset] = value;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore