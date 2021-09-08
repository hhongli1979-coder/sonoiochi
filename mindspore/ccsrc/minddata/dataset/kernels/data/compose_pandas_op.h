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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_COMPOSE_PANDAS_OP_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_COMPOSE_PANDAS_OP_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/kernels/ir/tensor_operation.h"

namespace mindspore {
namespace dataset {
class ComposePandasOp : public TensorOp {
 public:
  /// constructor
  /// \param[in] ops list of IR for TensorOps to compose into 1 TensorOp
  explicit ComposePandasOp(const std::vector<std::shared_ptr<TensorOperation>> &ops);

  /// default destructor
  ~ComposePandasOp() override = default;

  /// return the number of inputs the first tensorOp in compose takes
  /// \return number of input tensors
  uint32_t NumInput() override { return ops_.front()->NumInput(); }

  /// return the number of outputs the last tensorOp in compose produces
  /// \return number of output tensors
  uint32_t NumOutput() override { return ops_.back()->NumOutput(); }

  /// \param[in] inputs
  /// \param[out] outputs
  /// \return  Status code
  Status OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) override;

  /// \param[in] inputs
  /// \param[out] outputs
  /// \return Status code
  Status OutputType(const std::vector<DataType> &inputs, std::vector<DataType> &outputs) override;

  /// \param[in] input
  /// \param[out] output
  /// \return Status code
  Status Compute(const TensorRow &input, TensorRow *output) override;

  std::string Name() const override { return kComposePandasOp; }

 private:
  std::vector<std::shared_ptr<TensorOperation>> ops_ir_;
  std::vector<std::shared_ptr<TensorOp>> ops_;
  bool init_ops_;
  std::mutex mutex_;
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_KERNELS_COMPOSE_PANDAS_OP_
