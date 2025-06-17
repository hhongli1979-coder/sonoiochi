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
#ifndef NNACL_TREE_ENSEMBLE_CLASSIFIER_PARAMETER_H_
#define NNACL_TREE_ENSEMBLE_CLASSIFIER_PARAMETER_H_

#include "nnacl/op_base.h"
#define POST_TRANSFORM_MAX_LEN 16
typedef struct TreeEnsembleClassifierParameter {
  OpParameter op_parameter_;
  int32_t class_ids_size_;
  int32_t class_nodeids_size_;
  int32_t class_treeids_size_;
  int32_t class_weights_size_;
  int32_t classlabels_int64s_size_;
  int32_t nodes_falsenodeids_size_;
  int32_t nodes_featureids_size_;
  int32_t nodes_missing_value_tracks_true_size_;
  int32_t nodes_modes_nodes_num_;
  int32_t nodes_nodeids_size_;
  int32_t nodes_treeids_size_;
  int32_t nodes_truenodeids_size_;
  int32_t nodes_values_size_;
  int32_t post_transform_len_;
  int32_t *class_ids_;
  int32_t *class_nodeids_;
  int32_t *class_treeids_;
  float *class_weights_;
  int32_t *classlabels_int64s_;
  int32_t *nodes_falsenodeids_;
  int32_t *nodes_featureids_;
  int32_t *nodes_missing_value_tracks_true_;
  char *nodes_modes_;
  int32_t *nodes_nodeids_;
  int32_t *nodes_treeids_;
  int32_t *nodes_truenodeids_;
  float *nodes_values_;
  char post_transform_[POST_TRANSFORM_MAX_LEN];

} TreeEnsembleClassifierParameter;

#endif  // NNACL_TREE_ENSEMBLE_CLASSIFIER_PARAMETER_H_
