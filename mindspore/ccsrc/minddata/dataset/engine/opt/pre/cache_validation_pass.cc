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

#include <memory>
#include "minddata/dataset/engine/opt/pre/cache_validation_pass.h"

#include "minddata/dataset/engine/ir/datasetops/concat_node.h"
#include "minddata/dataset/engine/ir/datasetops/filter_node.h"
#include "minddata/dataset/engine/ir/datasetops/map_node.h"
#include "minddata/dataset/engine/ir/datasetops/repeat_node.h"
#include "minddata/dataset/engine/ir/datasetops/zip_node.h"
#include "minddata/dataset/include/transforms.h"

namespace mindspore {
namespace dataset {

// Constructor
CacheValidationPass::CacheValidationPass() : is_cached_(false), is_mappable_(false) {}

// Returns an error if ZipOp exists under a cache
Status CacheValidationPass::Visit(std::shared_ptr<ZipNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::Visit(<ZipNode>): visiting " << node->Name() << ".";
  if (is_cached_) {
    RETURN_STATUS_UNEXPECTED("ZipNode is not supported as a descendant operator under a cache.");
  }
  return Status::OK();
}

// Returns an error if MapNode with non-deterministic tensor operations exists under a cache
Status CacheValidationPass::Visit(std::shared_ptr<MapNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::Visit(<MapNode>): visiting " << node->Name() << ".";
  if (node->IsCached()) {
    // If Map is created to be cached, set the flag indicating we found an operation with a cache.
    is_cached_ = true;
    auto tfuncs = node->TensorOperations();
    for (size_t i = 0; i < tfuncs.size(); i++) {
      if (!tfuncs[i]->IsDeterministic()) {
        RETURN_STATUS_UNEXPECTED(
          "MapNode with non-deterministic operations is not supported as a descendant of cache.");
      }
    }
  }
  return Status::OK();
}

// Returns an error if ConcatOp exists under a cache
Status CacheValidationPass::Visit(std::shared_ptr<ConcatNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::Visit(<ConcatNode>): visiting " << node->Name() << ".";
  if (is_cached_) {
    RETURN_STATUS_UNEXPECTED("ConcatNode is not supported as a descendant operator under a cache.");
  }
  return Status::OK();
}

// Returns an error if FilterNode exists under a cache
Status CacheValidationPass::Visit(std::shared_ptr<FilterNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::Visit(<FilterNode>): visiting " << node->Name() << ".";
  if (is_cached_) {
    RETURN_STATUS_UNEXPECTED("FilterNode is not supported as a descendant operator under a cache.");
  }
  return Status::OK();
}

// Identifies this node is cached and/or is a mappable dataset
Status CacheValidationPass::Visit(std::shared_ptr<SourceNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::Visit(<SourceNode>): visiting " << node->Name() << ".";
  if (is_cached_ && node->IsCached()) {
    RETURN_STATUS_UNEXPECTED("Operation with cache under another cache is not supported.");
  }
  // Check if this is an operation in which a cache is specified
  if (node->IsCached()) {
    is_cached_ = true;
  }
  // Check this is a mappable leaf dataset
  if (node->IsMappable()) {
    is_mappable_ = true;
  }
  return Status::OK();
}

// Flag an error if we have a cache over another cache
Status CacheValidationPass::Visit(std::shared_ptr<DatasetNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::Visit(<DatasetNode>): visiting " << node->Name() << ".";
  if (is_cached_ && node->IsCached()) {
    RETURN_STATUS_UNEXPECTED("Operation with cache under another cache is not supported.");
  }
  return Status::OK();
}

// Returns an error if MappableSource <- Repeat <- Node with a cache
// Because there is no operator in the cache hit stream to consume EoEs, caching above repeat causes problem.
Status CacheValidationPass::VisitAfter(std::shared_ptr<RepeatNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::VisitAfter(<RepeatNode>): visiting " << node->Name() << ".";
  if (is_cached_ && is_mappable_) {
    RETURN_STATUS_UNEXPECTED("Repeat is not supported over a mappable dataset but under a cache.");
  }
  return Status::OK();
}

// Reset the flag when all descendants are visited
Status CacheValidationPass::VisitAfter(std::shared_ptr<DatasetNode> node, bool *modified) {
  MS_LOG(DEBUG) << "CacheValidationPass::VisitAfter(<DatasetNode>): visiting " << node->Name() << ".";
  is_cached_ = false;
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
