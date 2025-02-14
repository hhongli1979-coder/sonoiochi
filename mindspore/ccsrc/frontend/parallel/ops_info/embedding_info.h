/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_EMBEDDING_INFO_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_EMBEDDING_INFO_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "frontend/parallel/auto_parallel/operator_costmodel.h"
#include "frontend/parallel/ops_info/operator_info.h"
#include "frontend/parallel/ops_info/gather_info.h"
#include "frontend/parallel/strategy.h"
#include "ir/value.h"
#include "utils/hash_map.h"

namespace mindspore {
namespace parallel {
class BatchImplEm : public BatchImpl {
 public:
  BatchImplEm(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape)
      : BatchImpl(name, inputs_shape, outputs_shape, 0) {}
  ~BatchImplEm() override = default;

 private:
  int64_t batch_dims_ = 0;
  int64_t axis_ = 0;
};

class NormalImplEm : public NormalImpl {
 public:
  NormalImplEm(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape)
      : NormalImpl(name, inputs_shape, outputs_shape, 0) {}
  ~NormalImplEm() override = default;
  int64_t axis_ = 0;
};

class ManualImplEm : public ManualImpl {
 public:
  ManualImplEm(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape)
      : ManualImpl(name, inputs_shape, outputs_shape, 0) {}
  ~ManualImplEm() override = default;

 private:
  Shape param_split_shapes_;
  Shape index_offsets_;
  int64_t axis_ = 0;
};

class ShardAxisImplEm : public ShardAxisImpl {
public:
    ShardAxisImplEm(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape)
        : ShardAxisImpl(name, inputs_shape, outputs_shape, 0) {}
  ~ShardAxisImplEm() override = default;
  virtual Status InferBias();
  Status InferReplaceGraph(const CNodePtr &cnode) override;
  int64_t axis_ = 0;

};

class ShardBatchAndAxisImplEm : public ShardAxisImpl {
 public:
  ShardBatchAndAxisImplEm(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape)
      : ShardAxisImpl(name, inputs_shape, outputs_shape, 0) {}
  ~ShardBatchAndAxisImplEm() override = default;
  Status InferBias() override;
  int64_t axis_ = 0;
};

class ShardBatchAxisAndSpImplEm : public ShardBatchAxisAndSpImpl {
 public:
  ShardBatchAxisAndSpImplEm(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape)
      : ShardBatchAxisAndSpImpl(name, inputs_shape, outputs_shape, 0) {}
  ~ShardBatchAxisAndSpImplEm() override = default;
  int64_t axis_ = 0;
};

class EmbeddingInfo : public GatherInfo {
 public:
  EmbeddingInfo(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape,
                  const PrimitiveAttrs &attrs, const std::string &replace_op_name = EMBEDDING)
      : GatherInfo(name, inputs_shape, outputs_shape, attrs, replace_op_name) {
        std::reverse(this->inputs_shape_.begin(), this->inputs_shape_.end());
    }
  ~EmbeddingInfo() override = default;

 protected:
  int64_t batch_dims_ = 0;
  int64_t axis_ = 0;
  Status CheckStrategy(const StrategyPtr &strategy) override;
  Status GetAttrs() override;
  std::string replace_op_name_ = EMBEDDING;
};
}  // namespace parallel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_EMBEDDING_INFO_H_