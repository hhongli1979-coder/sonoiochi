/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/ir/datasetops/source/mappable_generator_node.h"
#include "minddata/dataset/engine/datasetops/source/mappable_generator_op.h"

namespace mindspore {
namespace dataset {
Status MappableGeneratorNode::Build(std::vector<std::shared_ptr<DatasetOp>> *const node_ops) {
  auto data_schema = std::make_unique<DataSchema>();
  if (schema_ != nullptr) {
    column_names_.clear();
    column_types_.clear();
    std::string schema_json_string = schema_->to_json();
    RETURN_IF_NOT_OK(data_schema->LoadSchemaString(schema_json_string, {}));

    for (int32_t i = 0; i < data_schema->NumColumns(); i++) {
      ColDescriptor col = data_schema->Column(i);
      column_names_.push_back(col.Name());
      column_types_.push_back((col.Type()));
    }
  }
  // A mappable generator node should have a sampler
  RETURN_UNEXPECTED_IF_NULL(sampler_);
  std::shared_ptr<SamplerRT> sampler_rt = nullptr;
  RETURN_IF_NOT_OK(sampler_->SamplerBuild(&sampler_rt));

  auto op = std::make_shared<MappableGeneratorOp>(generator_function_, column_names_, column_types_,
                                                  connector_que_size_, sampler_rt, num_parallel_workers_);
  if (python_mp_) {
    op->SetPythonMp(std::move(python_mp_));
  }
  op->SetNumRows(source_len_);
  op->SetTotalRepeats(GetTotalRepeats());
  op->SetNumRepeatsPerEpoch(GetNumRepeatsPerEpoch());
  node_ops->push_back(op);

  return Status::OK();
}

std::shared_ptr<DatasetNode> MappableGeneratorNode::Copy() {
  std::shared_ptr<MappableGeneratorNode> node;
  if (schema_ == nullptr) {
    node = std::make_shared<MappableGeneratorNode>(generator_function_, column_names_, column_types_, source_len_,
                                                   sampler_, num_parallel_workers_, python_mp_);
  } else {
    node = std::make_shared<MappableGeneratorNode>(generator_function_, schema_, source_len_, sampler_,
                                                   num_parallel_workers_, python_mp_);
  }
  node->SetNumWorkers(num_workers_);
  node->SetConnectorQueueSize(connector_que_size_);
  return node;
}
}  // namespace dataset
}  // namespace mindspore
