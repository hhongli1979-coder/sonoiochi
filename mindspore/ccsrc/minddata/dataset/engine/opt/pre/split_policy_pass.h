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

#ifndef DATASET_ENGINE_OPT_PASS_PRE_SPLIT_POLICY_INJECTION_PASS_H_
#define DATASET_ENGINE_OPT_PASS_PRE_SPLIT_POLICY_INJECTION_PASS_H_

#include <memory>
#include <string>
#include <vector>
#include "minddata/dataset/engine/opt/pass.h"

namespace mindspore {
namespace dataset {

class DatasetOp;

/// \class SplitPolicyInjectionPass split_policy_pass.h
/// \brief This is a pre pass that drives the injection of any nodes that could not be directly injected from the api
///     parsing.
class SplitPolicyInjectionPass : public IRTreePass {
  /// \class InjectionFinder
  /// \brief This is a nested node pass class whose job is to parse the tree and perform any identification logic for
  ///     operators that need to be injected.  It is run first by the main injection pass to find out what operators
  ///     it may need to inject.
  class InjectionFinder : public IRNodePass {
   public:
    /// \brief Constructor
    explicit InjectionFinder(std::shared_ptr<DatasetNode> node);

    /// \brief Destructor
    ~InjectionFinder() = default;

    /// \brief Register the MultiTransferNode for further action.
    /// \param[in] node The node being visited
    /// \param[in, out] modified Indicator if the node was changed at all
    /// \return Status The status code returned
    Status VisitAfter(std::shared_ptr<MultiTransferNode> node, bool *const modified) override;

    /// \brief Getter
    std::shared_ptr<DatasetNode> injection_point() { return injection_point_; }

   private:
    std::shared_ptr<DatasetNode> injection_point_;
  };

 public:
  /// \brief Constructor
  SplitPolicyInjectionPass();

  /// \brief Destructor
  ~SplitPolicyInjectionPass() = default;

  /// \brief Runs an injection pass to inject in operators needed at the pre pass stage
  /// \param[in, out] root_ir Root node for tree to operate on.
  /// \param[in, out] modified Indicate if the tree was modified.
  /// \return Status The status code returned
  Status RunOnTree(std::shared_ptr<DatasetNode> root_ir, bool *const modified) override;

 private:
  // Find and returns the name columns provided by user
  /// \param[in] input_ir_node  the root node of the subtree we want to process
  /// \param[out] col_names a vector containing column names
  /// \return Status The status code returned
  Status FindColumnNames(const std::shared_ptr<DatasetNode> &input_ir_node, std::vector<std::string> *col_names);
};
}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_ENGINE_OPT_PASS_PRE_SPLIT_POLICY_INJECTION_PASS_H_
