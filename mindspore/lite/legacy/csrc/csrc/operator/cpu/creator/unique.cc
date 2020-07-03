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

#include "unique.h"
#include <algorithm>
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpUnique::OpUnique(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpUnique");
  name = opDef.name()->data();
}

int OpUnique::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != uniqueInputNum) {
    MS_LOGE("Op unique should has %d input, not %zu", uniqueInputNum, inputs.size());
    return RET_ERROR;
  }
  if (inputs.front()->GetNDim() != uniqueInputDim) {
    MS_LOGE("Op unique input should be %d dim, not %zu", uniqueInputDim, inputs.front()->GetDims().size());
    return RET_ERROR;
  }
  if (outputs.size() != uniqueOutputNum) {
    MS_LOGE("Op unique should has %d output, not %zu", uniqueOutputNum, inputs.size());
    return RET_ERROR;
  }

  auto inTensor = inputs.front();
  for (int i = 0; i < uniqueOutputNum; i++) {
    outputs[i]->SetDims(inTensor->GetDims());
    outputs[i]->SetFormat(inTensor->GetFormat());
  }
  outputs[0]->SetDataType(inTensor->GetDataType());
  outputs[1]->SetDataType(DataType_DT_INT32);

  return RET_OK;
}

template <typename T>
int OpUnique::UniqueRun(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto inTensor = inputs[0];
  MS_ASSERT(inTensor != nullptr);

  // set dims
  Vector<T> dataSet;      // value data
  Vector<int32_t> index;  // index  data
  auto inData = (T *)(inTensor->GetData());
  if (inData == nullptr) {
    MS_LOGE("OpUnique %s input data is null.", name.c_str());
    return RET_ERROR;
  }

  for (size_t i = 0; i < inTensor->GetElementSize(); i++) {
    auto itr = std::find(dataSet.begin(), dataSet.end(), inData[i]);
    if (itr != dataSet.end()) {
      index.push_back(itr - dataSet.begin());
    } else {
      index.push_back(dataSet.size());
      dataSet.push_back(inData[i]);
    }
  }

  outputs[0]->FreeData();
  outputs[0]->SetDims({(int64_t)dataSet.size()});

  // set value data
  auto status = outputs[0]->MallocData();
  if (status != RET_OK) {
    MS_LOGE("OutTensor0 MallocData error: %d, nodeName: %s", status, name.c_str());
    return RET_ERROR;
  }
  MS_ASSERT(outputs[0]->GetData() != nullptr);
  (void)memcpy(outputs[0]->GetData(), dataSet.data(), dataSet.size() * sizeof(T));

  // set index data
  MS_ASSERT(outputs[1]->GetData() != nullptr);
  (void)memcpy(outputs[1]->GetData(), index.data(), index.size() * sizeof(int32_t));
  return RET_OK;
}

int OpUnique::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  int ret = 0;
  switch (inputs[0]->GetDataType()) {
    case DataType_DT_UINT8: {
      ret = UniqueRun<uint8_t>(inputs, outputs);
    } break;
    case DataType_DT_INT32: {
      ret = UniqueRun<int32_t>(inputs, outputs);
    } break;
    case DataType_DT_FLOAT: {
      ret = UniqueRun<float>(inputs, outputs);
    } break;
    case DataType_DT_INT8: {
      ret = UniqueRun<int8_t>(inputs, outputs);
    } break;
    case DataType_DT_UINT32: {
      ret = UniqueRun<uint32_t>(inputs, outputs);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", inputs[0]->GetDataType());
      return RET_ERROR;
    }
  }
  return ret;
}

OpBase *UniqueCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpUnique> op(new (std::nothrow) OpUnique(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new OpReverse return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReverse InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpReverse Init Failed");
    return nullptr;
  }
  return op.release();
}

REG_OP(kCPU, OpT_Unique, UniqueCreate)
}  // namespace predict_c
}  // namespace mindspore
