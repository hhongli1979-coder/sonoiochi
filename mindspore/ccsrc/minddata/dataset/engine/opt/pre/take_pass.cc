/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/opt/pre/take_pass.h"

#include <string>
#include "minddata/dataset/engine/ir/datasetops/source/minddata_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/generator_node.h"
#include "minddata/dataset/engine/ir/datasetops/source/samplers/prebuilt_sampler_ir.h"
#include "minddata/dataset/engine/ir/datasetops/source/samplers/sequential_sampler_ir.h"
#include "minddata/dataset/engine/ir/datasetops/take_node.h"
#include "minddata/dataset/include/dataset/datasets.h"
#include "minddata/mindrecord/include/shard_sequential_sample.h"

namespace mindspore {
namespace dataset {

Status TakePass::Visit(std::shared_ptr<TakeNode> node, bool *const modified) {
  *modified = false;
  take_count_ = node->Count();
  MS_LOG(ERROR) << "take take_count_ " << take_count_;
  return Status::OK();
}

Status TakePass::Visit(std::shared_ptr<GeneratorNode> node, bool *const modified) {
  if (take_count_ == 0) {
    // no need to modify pipeline
    return Status::OK();
  }

  if (node->IsMappableSource()) {
    MS_LOG(ERROR) << "GeneratorNode, this is node " << node->Name();
    auto sampler = std::make_shared<SequentialSamplerObj>(0, take_count_);
    MS_LOG(ERROR) << "AddChildSampler";
    RETURN_IF_NOT_OK(sampler->AddChildSampler(node->Sampler()));
    node->SetSampler(sampler);
    MS_LOG(ERROR) << "AddChildSampler end";
  } else {
    MS_LOG(ERROR) << "Generator with NonMappableDataSource, this is node " << node->Name();
    node->SetSourceLen(take_count_);
    MS_LOG(ERROR) << "SetSourceLen end";
  }
  return Status::OK();
}

Status TakePass::Visit(std::shared_ptr<MindDataNode> node, bool *const modified) {
  if (take_count_ == 0) {
    // no need to modify pipeline
    return Status::OK();
  }
  MS_LOG(ERROR) << "MindDataNode, this is node " << node->Name();

  auto sampler = std::dynamic_pointer_cast<PreBuiltSamplerObj>(node->OriSampler());
  auto mr_sampler = sampler->MRSampler();
  MS_LOG(ERROR) << "MindDataNode SetChildOp";
  auto seq_sampler = std::make_shared<mindrecord::ShardSequentialSample>(take_count_, static_cast<int64_t>(0));
  mr_sampler->SetChildOp(seq_sampler);
  MS_LOG(ERROR) << "MindDataNode SetChildOp end";

  return Status::OK();
}

Status TakePass::Visit(std::shared_ptr<MappableSourceNode> node, bool *const modified) {
  if (take_count_ == 0) {
    // no need to modify pipeline
    return Status::OK();
  }

  if (node->Name() == kGeneratorNode) {
    MS_LOG(ERROR) << "MappableDataSource, but this is node is " << node->Name();
    return Status::OK();
  }

  MS_LOG(ERROR) << "MappableDataSource, this is node " << node->Name();
  auto sampler = std::make_shared<SequentialSamplerObj>(0, take_count_);
  MS_LOG(ERROR) << "AddChildSampler";
  RETURN_IF_NOT_OK(sampler->AddChildSampler(node->Sampler()));
  node->SetSampler(sampler);
  MS_LOG(ERROR) << "AddChildSampler end";

  return Status::OK();
}

Status TakePass::Visit(std::shared_ptr<NonMappableSourceNode> node, bool *const modified) {
  if (take_count_ == 0) {
    // no need to modify pipeline
    return Status::OK();
  }
  MS_LOG(ERROR) << "NonMappableDataSource, this is node " << node->Name();
  node->SetNumSamples(take_count_);
  MS_LOG(ERROR) << "SetNumSamples end";
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
