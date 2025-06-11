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
#include "src/common/ops/populate/populate_register.h"
#include "nnacl/tree_ensemble_classifier_parameter.h"
using mindspore::schema::PrimitiveType_TreeEnsembleClassifier;

namespace mindspore {
namespace lite {
OpParameter *PopulateTreeEnsembleClassifierParameter(const void *prim) {
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  auto primitive = static_cast<const schema::Primitive *>(prim);
  auto value = primitive->value_as_TreeEnsembleClassifier();
  if (value == nullptr) {
    MS_LOG(ERROR) << "TreeEnsembleClassifier value is nullptr!";
    return nullptr;
  }

  auto *param = reinterpret_cast<TreeEnsembleClassifierParameter *>(malloc(sizeof(TreeEnsembleClassifierParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc TreeEnsembleClassifierParameter failed!";
    return nullptr;
  }
  memset(param, 0, sizeof(TreeEnsembleClassifierParameter));

  param->op_parameter_.type_ = primitive->value_type();
  auto cls_ids = value->class_ids();
  if (cls_ids == nullptr) {
    MS_LOG(ERROR) << "class_ids is nullptr!";
    free(param);
    return nullptr;
  }
  size_t ids_size = cls_ids->size();
  param->class_ids_size_ = ids_size;
  param->class_ids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->class_ids_ == nullptr) {
    MS_LOG(ERROR) << "malloc cls_ids failed!size: " << ids_size * sizeof(int);
    free(param);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->class_ids_[i] = cls_ids->Get(i);
  }

  auto class_nodeids = value->class_nodeids();
  if (class_nodeids == nullptr) {
    MS_LOG(ERROR) << "class_nodeids is nullptr!";
    free(param);
    free(param->class_ids_);
    return nullptr;
  }
  ids_size = class_nodeids->size();
  param->class_nodeids_size_ = ids_size;
  param->class_nodeids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->class_nodeids_ == nullptr) {
    MS_LOG(ERROR) << "malloc class_nodeids_ failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->class_nodeids_[i] = class_nodeids->Get(i);
  }

  auto class_treeids = value->class_treeids();
  if (class_treeids == nullptr) {
    MS_LOG(ERROR) << "class_treeids is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    return nullptr;
  }

  ids_size = class_treeids->size();
  param->class_treeids_size_ = ids_size;
  param->class_treeids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->class_treeids_ == nullptr) {
    MS_LOG(ERROR) << "malloc class_treeids failed! size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->class_treeids_[i] = class_treeids->Get(i);
  }

  auto class_weights = value->class_weights();
  if (class_weights == nullptr) {
    MS_LOG(ERROR) << "class_weights is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    return nullptr;
  }
  size_t class_weights_size = class_weights->size();
  param->class_weights_size_ = class_weights_size;
  param->class_weights_ = (float *)malloc(class_weights_size * sizeof(float));
  if (param->class_weights_ == nullptr) {
    MS_LOG(ERROR) << "malloc class_weights failed!size: " << class_weights_size * sizeof(float);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    return nullptr;
  }
  for (size_t i = 0; i < class_weights_size; ++i) {
    param->class_weights_[i] = class_weights->Get(i);
  }

  auto classlabels_int64s = value->classlabels_int64s();
  if (classlabels_int64s == nullptr) {
    MS_LOG(ERROR) << "classlabels_int64s is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    return nullptr;
  }
  ids_size = classlabels_int64s->size();
  param->classlabels_int64s_size_ = ids_size;
  param->classlabels_int64s_ = (int *)malloc(ids_size * sizeof(int));
  if (param->classlabels_int64s_ == nullptr) {
    MS_LOG(ERROR) << "malloc classlabels_int64s failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->classlabels_int64s_[i] = classlabels_int64s->Get(i);
  }

  auto nodes_falsenodeids = value->nodes_falsenodeids();
  if (nodes_falsenodeids == nullptr) {
    MS_LOG(ERROR) << "nodes_falsenodeids is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    return nullptr;
  }
  ids_size = nodes_falsenodeids->size();
  param->nodes_falsenodeids_size_ = ids_size;
  param->nodes_falsenodeids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->nodes_falsenodeids_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_falsenodeids failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_falsenodeids_[i] = nodes_falsenodeids->Get(i);
  }

  // nodes_featureids
  auto nodes_featureids = value->nodes_featureids();
  if (nodes_featureids == nullptr) {
    MS_LOG(ERROR) << "nodes_featureids is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    return nullptr;
  }
  ids_size = nodes_featureids->size();
  param->nodes_featureids_size_ = ids_size;
  param->nodes_featureids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->nodes_featureids_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_featureids_ failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_featureids_[i] = nodes_featureids->Get(i);
  }

  // nodes_missing_value_tracks_true
  auto nodes_missing_value_tracks_true = value->nodes_missing_value_tracks_true();
  if (nodes_missing_value_tracks_true == nullptr) {
    MS_LOG(ERROR) << "nodes_missing_value_tracks_true is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    return nullptr;
  }
  ids_size = nodes_missing_value_tracks_true->size();
  param->nodes_missing_value_tracks_true_size_ = ids_size;
  param->nodes_missing_value_tracks_true_ = (int *)malloc(ids_size * sizeof(int));
  if (param->nodes_missing_value_tracks_true_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_missing_value_tracks_true_ failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_missing_value_tracks_true_[i] = nodes_missing_value_tracks_true->Get(i);
  }

  // nodes_nodeids
  auto nodes_nodeids = value->nodes_nodeids();
  if (nodes_nodeids == nullptr) {
    MS_LOG(ERROR) << "nodes_nodeids is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    return nullptr;
  }
  ids_size = nodes_nodeids->size();
  param->nodes_nodeids_size_ = ids_size;
  param->nodes_nodeids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->nodes_nodeids_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_nodeids_ failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_nodeids_[i] = nodes_nodeids->Get(i);
  }

  // nodes_treeids
  auto nodes_treeids = value->nodes_treeids();
  if (nodes_treeids == nullptr) {
    MS_LOG(ERROR) << "nodes_treeids is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    return nullptr;
  }
  ids_size = nodes_treeids->size();
  param->nodes_treeids_size_ = ids_size;
  param->nodes_treeids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->nodes_treeids_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_treeids_ failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_treeids_[i] = nodes_treeids->Get(i);
  }

  // nodes_truenodeids
  auto nodes_truenodeids = value->nodes_truenodeids();
  if (nodes_truenodeids == nullptr) {
    MS_LOG(ERROR) << "nodes_truenodeids is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    return nullptr;
  }
  ids_size = nodes_truenodeids->size();
  param->nodes_truenodeids_size_ = ids_size;
  param->nodes_truenodeids_ = (int *)malloc(ids_size * sizeof(int));
  if (param->nodes_truenodeids_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_truenodeids failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_truenodeids_[i] = nodes_truenodeids->Get(i);
  }

  // nodes_values
  auto nodes_values = value->nodes_values();
  if (nodes_values == nullptr) {
    MS_LOG(ERROR) << "nodes_values is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    free(param->nodes_truenodeids_);
    return nullptr;
  }
  ids_size = nodes_values->size();
  param->nodes_values_size_ = ids_size;
  param->nodes_values_ = (float *)malloc(ids_size * sizeof(float));
  if (param->nodes_values_ == nullptr) {
    MS_LOG(ERROR) << "malloc nodes_values_ failed!size: " << ids_size * sizeof(int);
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    free(param->nodes_truenodeids_);
    return nullptr;
  }
  for (size_t i = 0; i < ids_size; ++i) {
    param->nodes_values_[i] = nodes_values->Get(i);
  }

  // post_transform
  auto post_transform = value->post_transform();
  if (post_transform == nullptr) {
    MS_LOG(ERROR) << "post_transform is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    free(param->nodes_truenodeids_);
    free(param->nodes_values_);
    return nullptr;
  }
  auto post_transform_size = post_transform->size();
  if (post_transform_size > POST_TRANSFORM_MAX_LEN) {
    MS_LOG(ERROR) << "Invalid post_transform len: " << post_transform_size;
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    free(param->nodes_truenodeids_);
    free(param->nodes_values_);
    return nullptr;
  }
  (void)memcpy(param->post_transform_, post_transform->c_str(), post_transform_size);

  // todo: nodes_modes
  auto nodes_modes = value->nodes_modes();
  if (nodes_modes == nullptr) {
    MS_LOG(ERROR) << "nodes_modes is nullptr!";
    free(param);
    free(param->class_ids_);
    free(param->class_nodeids_);
    free(param->class_treeids_);
    free(param->class_weights_);
    free(param->classlabels_int64s_);
    free(param->nodes_falsenodeids_);
    free(param->nodes_featureids_);
    free(param->nodes_missing_value_tracks_true_);
    free(param->nodes_nodeids_);
    free(param->nodes_treeids_);
    free(param->nodes_truenodeids_);
    free(param->nodes_values_);
    return nullptr;
  }
  auto nodes_modes_size = nodes_modes->size();

  param->nodes_modes_ = (char *)malloc(nodes_modes_size * 16);
  memset(param->nodes_modes_, 0, nodes_modes_size * 16);
  for (size_t i = 0; i < nodes_modes_size; ++i) {
    auto *str = nodes_modes->Get(i);
    if (str == nullptr) {
      MS_LOG(ERROR) << "nodes_modes->Get(" << i << ") is nullptr!";
      free(param);
      free(param->class_ids_);
      free(param->class_nodeids_);
      free(param->class_treeids_);
      free(param->class_weights_);
      free(param->classlabels_int64s_);
      free(param->nodes_falsenodeids_);
      free(param->nodes_featureids_);
      free(param->nodes_missing_value_tracks_true_);
      free(param->nodes_nodeids_);
      free(param->nodes_treeids_);
      free(param->nodes_truenodeids_);
      free(param->nodes_values_);
      return nullptr;
    }
    memcpy(param->nodes_modes_ + i * 16, str->c_str(), str->size());
  }
  return reinterpret_cast<OpParameter *>(param);
}

REG_POPULATE(PrimitiveType_TreeEnsembleClassifier, PopulateTreeEnsembleClassifierParameter, SCHEMA_CUR)
}  // namespace lite
}  // namespace mindspore
