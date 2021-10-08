/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/opt/pre/split_policy_pass.h"
#include "minddata/dataset/engine/opt/pre/deep_copy_pass.h"
#include "minddata/dataset/engine/runtime_context.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/engine/ir/datasetops/map_node.h"
#include "minddata/dataset/engine/ir/datasetops/root_node.h"
#include "minddata/dataset/engine/ir/datasetops/multi_transfer_node.h"
#include "minddata/dataset/engine/ir/datasetops/transfer_node.h"
#include "minddata/dataset/kernels/ir/vision/slice_patches_ir.h"

namespace mindspore {
namespace dataset {

// constructor
SplitPolicyInjectionPass::InjectionFinder::InjectionFinder(std::shared_ptr<DatasetNode> node)
    : injection_point_(nullptr) {}

Status SplitPolicyInjectionPass::InjectionFinder::VisitAfter(std::shared_ptr<MultiTransferNode> node,
                                                             bool *const modified) {
  // Assumption: There is only one MultiTransferNode in a pipeline. This assumption is not validated here.
  // Move the injection point to the child of this node.
  injection_point_ = node->Children()[0];
  return Status::OK();
}

// constructor
SplitPolicyInjectionPass::SplitPolicyInjectionPass() {}

// Find and returns the name columns provided by user
Status SplitPolicyInjectionPass::FindColumnNames(const std::shared_ptr<DatasetNode> &input_ir_node,
                                                 std::vector<std::string> *col_names) {
  RETURN_UNEXPECTED_IF_NULL(input_ir_node);

  // create execution tree on the cloned subtree and get the column names
  std::unique_ptr<NativeRuntimeContext> runtime_context = std::make_unique<NativeRuntimeContext>();
  RETURN_IF_NOT_OK(runtime_context->Init());
  auto consumer = std::make_shared<TreeGetters>();

  runtime_context->AssignConsumer(consumer);
  RETURN_IF_NOT_OK(consumer->Init(input_ir_node));
  RETURN_IF_NOT_OK(consumer->GetColumnNames(col_names));
  return Status::OK();
}
// Runs an injection pass to inject in operators needed at the pre pass stage
Status SplitPolicyInjectionPass::RunOnTree(std::shared_ptr<DatasetNode> root_ir, bool *const modified) {
  MS_LOG(INFO) << "Pre pass: SplitPolicy Injection pass started.";

  // First, run the finder to perform any injection info before we can go ahead to drive the op injection work.
  // The finder can make updates to the SplitPolicyInjectionPass object.
  SplitPolicyInjectionPass::InjectionFinder finder(root_ir);
  RETURN_IF_NOT_OK(finder.Run(root_ir, modified));

  // The first injection logic is to check if we should inject the slice patches op below MultiDeviceQueue op.
  // Do not inject the op if dataset_strategy does not require splitting based on width.
  std::shared_ptr<DatasetNode> node = finder.injection_point();
  RETURN_OK_IF_TRUE(node == nullptr);
  bool needs_splitting = false;
  if (GlobalContext::config_manager()->dataset_strategy().size() > 0) {
    auto first_col_strategy = GlobalContext::config_manager()->dataset_strategy()[0];
    CHECK_FAIL_RETURN_UNEXPECTED(first_col_strategy.size() > 0, "dataset_strategy for first column is empty!");
    if (first_col_strategy[first_col_strategy.size() - 1] > 1) {
      needs_splitting = true;
    }
  }
  if (needs_splitting) {
    std::vector<std::string> column_names;
    RETURN_IF_NOT_OK(FindColumnNames(node, &column_names));
    std::vector<std::vector<int32_t>> dataset_strategy = GlobalContext::config_manager()->dataset_strategy();
    CHECK_FAIL_RETURN_UNEXPECTED(
      dataset_strategy.size() == column_names.size(),
      "Number of entries in dataset_strategy must match the number of columns given by the user.");
    for (size_t idx = 0; idx < dataset_strategy.size(); idx++) {
      const auto &col_strategy = dataset_strategy[idx];
      std::vector<std::string> input_column = {column_names[idx]};

      CHECK_FAIL_RETURN_UNEXPECTED(col_strategy.size() >= 2,
                                   "dataset_strategy must contain values for at least 2 dimensions.");
      for (size_t col_idx = 0; col_idx < col_strategy.size() - 1; col_idx++) {
        CHECK_FAIL_RETURN_UNEXPECTED(col_strategy[col_idx] == 1,
                                     "dataset_strategy must be 1 for all dimensions except the last one.");
      }

      int32_t splits = col_strategy[col_strategy.size() - 1];
      auto slice_patches_node = std::make_shared<vision::SlicePatchesOperation>(1, splits, SliceMode::kDrop, 0);
      std::vector<std::shared_ptr<TensorOperation>> operations = {slice_patches_node};
      std::vector<std::string> output_columns;
      for (int32_t i = 0; i < splits; i++) {
        output_columns.emplace_back(input_column[0] + "_" + std::to_string(i));
      }
      auto map_node = std::make_shared<MapNode>(nullptr, operations, input_column, output_columns);
      RETURN_UNEXPECTED_IF_NULL(map_node);
      RETURN_IF_NOT_OK(node->InsertAbove(map_node));
    }
  }

  MS_LOG(INFO) << "Pre pass: SplitPolicy Injection pass complete.";
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
