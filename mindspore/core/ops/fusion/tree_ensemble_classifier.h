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

#ifndef MINDSPORE_CORE_OPS_TREE_ENSEMBLE_CLASSIFIER_H_
#define MINDSPORE_CORE_OPS_TREE_ENSEMBLE_CLASSIFIER_H_
#include <vector>

#include "mindapi/base/types.h"
#include "ops/base_operator.h"

namespace mindspore {
namespace ops {
constexpr auto kNameTreeEnsembleClassifier = "TreeEnsembleClassifier";
/// \brief TreeEnsembleClassifier defined TreeEnsembleClassifier operator prototype of lite.
class MIND_API TreeEnsembleClassifier : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(TreeEnsembleClassifier);
  /// \brief Constructor.
  TreeEnsembleClassifier() : BaseOperator(kNameTreeEnsembleClassifier) { InitIOName({"x"}, {"y", "z"}); }

  /// \brief Method to init the op's attributes.
  /// 
  void Init();

  void set_class_ids(const std::vector<int64_t> &cls_ids);
  std::vector<int64_t> get_class_ids() const;

  void set_class_nodeids(const std::vector<int64_t> &cls_nodeids);
  std::vector<int64_t> get_class_nodeids() const;

  void set_class_treeids(const std::vector<int64_t> &cls_treeids);
  std::vector<int64_t> get_class_treeids() const;

  void set_class_weights(const std::vector<float> &cls_weights);
  std::vector<float> get_class_weights() const;

  void set_classlabels_int64s(const std::vector<int64_t> &clslables_int64s);
  std::vector<int64_t> get_classlabels_int64s() const;

  void set_nodes_falsenodeids(const std::vector<int64_t> &nodes_falsenodeids);
  std::vector<int64_t> get_nodes_falsenodeids() const;

  void set_nodes_featureids(const std::vector<int64_t> &nodes_featureids);
  std::vector<int64_t> get_nodes_featureids() const;

  void set_nodes_missing_value_tracks_true(const std::vector<int64_t> &nodes_missing_value_tracks_true);
  std::vector<int64_t> get_nodes_missing_value_tracks_true() const;

  void set_nodes_modes(const std::vector<std::string> &nodes_modes);
  std::vector<std::string> get_nodes_modes() const;

  void set_nodes_nodeids(const std::vector<int64_t> &nodes_nodeids);
  std::vector<int64_t> get_nodes_nodeids() const;

  void set_nodes_treeids(const std::vector<int64_t> &nodes_treeids);
  std::vector<int64_t> get_nodes_treeids() const;

  void set_nodes_truenodeids(const std::vector<int64_t> &nodes_truenodeids);
  std::vector<int64_t> get_nodes_truenodeids() const;

  void set_nodes_values(const std::vector<float> &nodes_values);
  std::vector<float> get_nodes_values() const;

  void set_post_transform(const std::string &post_transform);
  std::string get_post_transform() const;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_TILE_FUSION_H_
