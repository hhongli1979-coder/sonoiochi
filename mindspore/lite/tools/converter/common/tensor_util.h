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

#ifndef MINDSPORE_PREDICT_TENSOR_UTIL_H
#define MINDSPORE_PREDICT_TENSOR_UTIL_H

#include <cmath>
#include <unordered_map>
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "utils/log_adapter.h"
#include "ir/dtype/type_id.h"


namespace mindspore {
namespace lite {
using STATUS = int;
size_t GetElementSize(const TensorDefT &tensor);

size_t GetElementSize(const TypeId &dataType);

size_t GetShapeSize(const TensorDefT &tensor);

std::unique_ptr<TensorDefT> CopyTensorDefT(const std::unique_ptr<TensorDefT> &);

size_t GetRefCount(SubGraphDefT *subGraph, uint32_t tensorIdx);

std::unique_ptr<QuantParamArrayT> CopyQuantParamArrayT(std::unique_ptr<QuantParamArrayT> &srcQuantParamArray);

std::unique_ptr<QuantParamArrayT> GetInTensorQuantParamArray(SubGraphDefT &subGraph, size_t tensorIdx);

std::unique_ptr<QuantParamArrayT> GetOutTensorQuantParamArray(SubGraphDefT &subGraph, size_t tensorIdx);

using MSGraphDefTPtr = std::shared_ptr<GraphDefT>;

enum TensorType { CONST = 0, GRAPH_INPUT = 1, OP_OUTPUT = 2, TF_CONST = 3 };

class TensorCache {
 public:
  TensorCache() {}

  ~TensorCache() { tensors.clear(); }

  int AddTensor(const std::string &name, TensorDefT *tensor, int TensorType) {
    index++;
    if (TensorType == CONST || TensorType == TF_CONST) {
      tensor->refCount = MSCONST_WEIGHT_REFCOUNT;
    }
    tensors.push_back(tensor);

    if (TensorType == GRAPH_INPUT) {
      graphInputs.push_back(index);
    }

    if (TensorType == GRAPH_INPUT || TensorType == OP_OUTPUT || TensorType == TF_CONST) {
      UpdateTensorIndex(name, index);
    }
    return index;
  }

  // find the name index
  int FindTensor(const std::string &name) {
    auto iter = tensorIndex.find(name);
    if (iter != tensorIndex.end()) {
      return iter->second;
    }
    return -1;
  }

  void UpdateTensorIndex(const std::string &name, int index) {
    auto iter = tensorIndex.find(name);
    if (iter != tensorIndex.end()) {
      tensorIndex[name] = index;
    } else {
      tensorIndex.insert(make_pair(name, index));
    }
  }

  // return allTensors
  const std::vector<TensorDefT *> &GetCachedTensor() const { return tensors; }

  const std::vector<int> &GetGraphInputs() const { return graphInputs; }

 private:
  std::vector<TensorDefT *> tensors;
  std::unordered_map<std::string, int> tensorIndex;
  std::vector<int> graphInputs;
  int index = -1;
};
}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_TENSOR_UTIL_H
