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

#ifndef MINDSPORE_LITE_SRC_TENSORLIST_H_
#define MINDSPORE_LITE_SRC_TENSORLIST_H_

#include <memory>
#include <vector>
#include "include/ms_tensor.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"
#include "schema/model_generated.h"
#include "src/tensor.h"

namespace mindspore {
namespace lite {

class TensorList : public mindspore::lite::Tensor {
 public:
  TensorList() = default;

  ~TensorList();

  // Note: src and dst tensorlist share one memory space:tensors_
  TensorList(const TensorList &other)
      : Tensor(other.data_type_, other.shape()),
        tensors_(other.tensors_),
        elementsNum_(other.elementsNum_),
        element_shape_(other.element_shape_),
        tensor_shape_(other.tensor_shape_),
        max_num_elements_(other.max_num_elements_) {}

  TensorList &operator=(const TensorList &tl);

  TensorList(TypeId dtype, size_t ele_num, std::vector<int> element_shape_,
             std::vector<std::vector<int> > tensor_shape);

  TensorList &CopyTensorList() const;

  void SetElementsNum(size_t ele_num) { this->elementsNum_ = ele_num; }

  void SetElementShape(const std::vector<int> &shape) { element_shape_ = shape; }
  std::vector<int> &GetElementShape() { return element_shape_; }

  void SetTensorShape(const std::vector<std::vector<int> > &shape) { tensor_shape_ = shape; }
  std::vector<std::vector<int> > &GetTensorShape() { return tensor_shape_; }

  void SetMaxNumElements(int ele_num) { max_num_elements_ = ele_num; }
  int GetMaxNumElements() const { return max_num_elements_; }

  int MallocData();
  int FreeData();
  int CopyTensorList(const TensorList &src, bool copy_data);
  int CopyTensorData(const TensorList &src);

  size_t Size() const override;

  int SetDataIndex(int index, Tensor *);
  Tensor const *GetDataIndex(int index);
  void *GetTensorMutableData(int index);

 protected:
  class Tensors {
   public:
    std::vector<Tensor *> values_;
  };
  // The following functions must be masked.
  int set_data(void *data) { return RET_OK; }
  void *data_c() const { return nullptr; }
  void *MutableData() override { return nullptr; }
  Tensors *tensors_;
  size_t elementsNum_ = 0;
  std::vector<int> element_shape_;
  std::vector<std::vector<int> > tensor_shape_;
  int max_num_elements_ = -1;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_TENSORLIST_H_
