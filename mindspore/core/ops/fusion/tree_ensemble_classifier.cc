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

#include "ops/fusion/tree_ensemble_classifier.h"

#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "ops/base_operator.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kClassIds = "class_ids";
constexpr auto kClassNodeids = "class_nodeids";
constexpr auto kClassTreeids = "class_treeids";
constexpr auto kClassWeights = "class_weights";
constexpr auto kClassLabelsInt64s = "classlabels_int64s";
constexpr auto kNodesFalseNodeIds = "nodes_falsenodeids";
constexpr auto kNodesFeatureIds = "nodes_featureids";
constexpr auto kNodesMissingValueTracksTrue = "nodes_missing_value_tracks_true";
constexpr auto kNodesModes = "nodes_modes";
constexpr auto kNodesNodeids = "nodes_nodeids";
constexpr auto kNodesTreeIds = "nodes_treeids";
constexpr auto kNodesTrueNodeIds = "nodes_truenodeids";
constexpr auto kNodesValues = "nodes_values";
constexpr auto kPostTransform = "post_transform";
} // namespace

MIND_API_OPERATOR_IMPL(TreeEnsembleClassifier, BaseOperator);
void TreeEnsembleClassifier::Init() {}

void TreeEnsembleClassifier::set_class_ids(const std::vector<int64_t> &cls_ids) {
	(void)this->AddAttr(kClassIds, api::MakeValue(cls_ids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_class_ids() const {
  auto value_ptr = GetAttr(kClassIds);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_class_nodeids(const std::vector<int64_t> &cls_nodeids) {
	(void)this->AddAttr(kClassNodeids, api::MakeValue(cls_nodeids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_class_nodeids() const {
  auto value_ptr = GetAttr(kClassNodeids);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_class_treeids(const std::vector<int64_t> &cls_treeids) {
	(void)this->AddAttr(kClassTreeids, api::MakeValue(cls_treeids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_class_treeids() const {
	auto value_ptr = GetAttr(kClassTreeids);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_class_weights(const std::vector<float> &cls_weights) {
	(void)this->AddAttr(kClassWeights, api::MakeValue(cls_weights));
}

std::vector<float> TreeEnsembleClassifier::get_class_weights() const {
	auto value_ptr = GetAttr(kClassWeights);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<float>>(value_ptr);
}

void TreeEnsembleClassifier::set_classlabels_int64s(const std::vector<int64_t> &clslables_int64s) {
	(void)this->AddAttr(kClassLabelsInt64s, api::MakeValue(clslables_int64s));
}

std::vector<int64_t> TreeEnsembleClassifier::get_classlabels_int64s() const {
	auto value_ptr = GetAttr(kClassLabelsInt64s);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_falsenodeids(const std::vector<int64_t> &nodes_falsenodeids) {
	(void)this->AddAttr(kNodesFalseNodeIds, api::MakeValue(nodes_falsenodeids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_nodes_falsenodeids() const {
	auto value_ptr = GetAttr(kNodesFalseNodeIds);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_featureids(const std::vector<int64_t> &nodes_featureids) {
	(void)this->AddAttr(kNodesFeatureIds, api::MakeValue(nodes_featureids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_nodes_featureids() const {
	auto value_ptr = GetAttr(kNodesFeatureIds);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_missing_value_tracks_true(const std::vector<int64_t> &nodes_missing_value_tracks_true) {
	(void)this->AddAttr(kNodesMissingValueTracksTrue, api::MakeValue(nodes_missing_value_tracks_true));
}

std::vector<int64_t> TreeEnsembleClassifier::get_nodes_missing_value_tracks_true() const {
	auto value_ptr = GetAttr(kNodesMissingValueTracksTrue);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_modes(const std::vector<std::string> &nodes_modes) {
	(void)this->AddAttr(kNodesModes, api::MakeValue(nodes_modes));
}

std::vector<std::string> TreeEnsembleClassifier::get_nodes_modes() const {
	auto value_ptr = GetAttr(kNodesModes);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<std::string>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_nodeids(const std::vector<int64_t> &nodes_nodeids) {
	(void)this->AddAttr(kNodesNodeids, api::MakeValue(nodes_nodeids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_nodes_nodeids() const {
	auto value_ptr = GetAttr(kNodesNodeids);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_treeids(const std::vector<int64_t> &nodes_treeids) {
	(void)this->AddAttr(kNodesTreeIds, api::MakeValue(nodes_treeids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_nodes_treeids() const {
	auto value_ptr = GetAttr(kNodesTreeIds);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_truenodeids(const std::vector<int64_t> &nodes_truenodeids) {
	(void)this->AddAttr(kNodesTrueNodeIds, api::MakeValue(nodes_truenodeids));
}

std::vector<int64_t> TreeEnsembleClassifier::get_nodes_truenodeids() const {
	auto value_ptr = GetAttr(kNodesTrueNodeIds);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void TreeEnsembleClassifier::set_nodes_values(const std::vector<float> &nodes_values) {
	(void)this->AddAttr(kNodesValues, api::MakeValue(nodes_values));
}

std::vector<float> TreeEnsembleClassifier::get_nodes_values() const {
	auto value_ptr = GetAttr(kNodesValues);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<float>>(value_ptr);
}

void TreeEnsembleClassifier::set_post_transform(const std::string &post_transform) {
	(void)this->AddAttr(kPostTransform, api::MakeValue(post_transform));
}

std::string TreeEnsembleClassifier::get_post_transform() const {
	auto value_ptr = GetAttr(kPostTransform);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::string>(value_ptr);
}
REGISTER_PRIMITIVE_C(kNameTreeEnsembleClassifier, TreeEnsembleClassifier);
}  // namespace ops
}  // namespace mindspore
