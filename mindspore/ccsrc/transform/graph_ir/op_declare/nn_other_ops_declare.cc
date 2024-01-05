/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "transform/graph_ir/op_declare/nn_other_ops_declare.h"
#include <vector>
#include <string>
namespace mindspore::transform {
// InitPartitionMap
INPUT_MAP(InitPartitionMap) = {{1, INPUT_DESC(ps_num)}, {2, INPUT_DESC(ps_ids)}};
ATTR_MAP(InitPartitionMap) = {{"partition_num", ATTR_DESC(partition_num, AnyTraits<int64_t>())}};
OUTPUT_MAP(InitPartitionMap) = EMPTY_OUTPUT_MAP;
REG_ADPT_DESC(InitPartitionMap, kNameInitPartitionMap, ADPT_DESC(InitPartitionMap))

// InitEmbeddingHashmap
INPUT_MAP(InitEmbeddingHashmap) = {{1, INPUT_DESC(table_id)}};
ATTR_MAP(InitEmbeddingHashmap) = {
  {"bucket_size", ATTR_DESC(bucket_size, AnyTraits<int32_t>())},
  {"value_total_len", ATTR_DESC(value_total_len, AnyTraits<int64_t>())},
  {"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<int64_t>())},
  {"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())},
  {"initializer_mode", ATTR_DESC(initializer_mode, AnyTraits<std::string>())},
  {"constant_value", ATTR_DESC(constant_value, AnyTraits<float>())},
  {"min", ATTR_DESC(min, AnyTraits<float>())},
  {"max", ATTR_DESC(max, AnyTraits<float>())},
  {"mu", ATTR_DESC(mu, AnyTraits<float>())},
  {"sigma", ATTR_DESC(sigma, AnyTraits<float>())},
  {"seed", ATTR_DESC(seed, AnyTraits<float>())},
  {"seed2", ATTR_DESC(seed2, AnyTraits<float>())},
  {"filter_mode", ATTR_DESC(filter_mode, AnyTraits<std::string>())},
  {"optimizer_mode", ATTR_DESC(optimizer_mode, AnyTraits<std::string>())},
  {"optimizer_params", ATTR_DESC(optimizer_params, AnyTraits<std::vector<float>>())},
};
OUTPUT_MAP(InitEmbeddingHashmap) = EMPTY_OUTPUT_MAP;
REG_ADPT_DESC(InitEmbeddingHashmap, kNameInitEmbeddingHashmap, ADPT_DESC(InitEmbeddingHashmap))

// EmbeddingTableImport
INPUT_MAP(EmbeddingTableImport) = {{1, INPUT_DESC(file_path)}, {2, INPUT_DESC(ps_id)}, {3, INPUT_DESC(table_id)}};
ATTR_MAP(EmbeddingTableImport) = {
  {"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<std::vector<int64_t>>())},
  {"value_total_len", ATTR_DESC(value_total_len, AnyTraits<std::vector<int64_t>>())},
  {"only_var_flag", ATTR_DESC(only_var_flag, AnyTraits<bool>())},
  {"file_type", ATTR_DESC(file_type, AnyTraits<std::string>())},
  {"table_name", ATTR_DESC(table_name, AnyTraits<std::vector<std::string>>())},
};
OUTPUT_MAP(EmbeddingTableImport) = EMPTY_OUTPUT_MAP;
REG_ADPT_DESC(EmbeddingTableImport, kNameEmbeddingTableImport, ADPT_DESC(EmbeddingTableImport))

// EmbeddingTableExport
INPUT_MAP(EmbeddingTableExport) = {{1, INPUT_DESC(file_path)}, {2, INPUT_DESC(ps_id)}, {3, INPUT_DESC(table_id)}};
ATTR_MAP(EmbeddingTableExport) = {
  {"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<std::vector<int64_t>>())},
  {"value_total_len", ATTR_DESC(value_total_len, AnyTraits<std::vector<int64_t>>())},
  {"export_mode", ATTR_DESC(export_mode, AnyTraits<std::string>())},
  {"only_var_flag", ATTR_DESC(only_var_flag, AnyTraits<bool>())},
  {"file_type", ATTR_DESC(file_type, AnyTraits<std::string>())},
  {"table_name", ATTR_DESC(table_name, AnyTraits<std::vector<std::string>>())},
  {"filter_export_flag", ATTR_DESC(filter_export_flag, AnyTraits<bool>())},
};
OUTPUT_MAP(EmbeddingTableExport) = EMPTY_OUTPUT_MAP;
REG_ADPT_DESC(EmbeddingTableExport, kNameEmbeddingTableExport, ADPT_DESC(EmbeddingTableExport))

// EmbeddingTableFind
INPUT_MAP(EmbeddingTableFind) = {{1, INPUT_DESC(table_id)}, {2, INPUT_DESC(keys)}};
ATTR_MAP(EmbeddingTableFind) = {{"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<int64_t>())},
                                {"default_value", ATTR_DESC(default_value, AnyTraits<float>())}};
OUTPUT_MAP(EmbeddingTableFind) = {{0, OUTPUT_DESC(values)}};
REG_ADPT_DESC(EmbeddingTableFind, kNameEmbeddingTableFind, ADPT_DESC(EmbeddingTableFind))

// EmbeddingTableFindAndInit
INPUT_MAP(EmbeddingTableFindAndInit) = {{1, INPUT_DESC(table_id)}, {2, INPUT_DESC(keys)}};
ATTR_MAP(EmbeddingTableFindAndInit) = {
  {"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<int64_t>())},
  {"value_total_len", ATTR_DESC(value_total_len, AnyTraits<int64_t>())},
  {"initializer_mode", ATTR_DESC(initializer_mode, AnyTraits<std::string>())},
  {"constant_value", ATTR_DESC(constant_value, AnyTraits<float>())},
  {"min", ATTR_DESC(min, AnyTraits<float>())},
  {"max", ATTR_DESC(max, AnyTraits<float>())},
  {"mu", ATTR_DESC(mu, AnyTraits<float>())},
  {"sigma", ATTR_DESC(sigma, AnyTraits<float>())},
  {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
  {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())},
  {"filter_mode", ATTR_DESC(filter_mode, AnyTraits<std::string>())},
  {"filter_freq", ATTR_DESC(filter_freq, AnyTraits<int64_t>())},
  {"default_key_or_value", ATTR_DESC(default_key_or_value, AnyTraits<bool>())},
  {"default_key", ATTR_DESC(default_key, AnyTraits<int64_t>())},
  {"default_value", ATTR_DESC(default_value, AnyTraits<float>())},
  {"optimizer_mode", ATTR_DESC(optimizer_mode, AnyTraits<std::string>())},
  {"optimizer_params", ATTR_DESC(optimizer_params, AnyTraits<std::vector<float>>())}};
OUTPUT_MAP(EmbeddingTableFindAndInit) = {{0, OUTPUT_DESC(values)}};
REG_ADPT_DESC(EmbeddingTableFindAndInit, kNameEmbeddingTableFindAndInit, ADPT_DESC(EmbeddingTableFindAndInit))

// EmbeddingApplyAdam
INPUT_MAP(EmbeddingApplyAdam) = {
  {1, INPUT_DESC(var_handle)}, {2, INPUT_DESC(beta1_power)}, {3, INPUT_DESC(beta2_power)}, {4, INPUT_DESC(lr)},
  {5, INPUT_DESC(beta1)},      {6, INPUT_DESC(beta2)},       {7, INPUT_DESC(epsilon)},     {8, INPUT_DESC(grad)},
  {9, INPUT_DESC(keys)},       {10, INPUT_DESC(global_step)}};
ATTR_MAP(EmbeddingApplyAdam) = {{"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<int64_t>())},
                                {"mask_zero", ATTR_DESC(mask_zero, AnyTraits<bool>())}};
OUTPUT_MAP(EmbeddingApplyAdam) = {{0, OUTPUT_DESC(var_handle)}};
REG_ADPT_DESC(EmbeddingApplyAdam, kNameEmbeddingApplyAdam, ADPT_DESC(EmbeddingApplyAdam))

// EmbeddingApplyAdamW
INPUT_MAP(EmbeddingApplyAdamW) = {
  {1, INPUT_DESC(var_handle)},   {2, INPUT_DESC(beta1_power)}, {3, INPUT_DESC(beta2_power)},   {4, INPUT_DESC(lr)},
  {5, INPUT_DESC(weight_decay)}, {6, INPUT_DESC(beta1)},       {7, INPUT_DESC(beta2)},         {8, INPUT_DESC(epsilon)},
  {9, INPUT_DESC(grad)},         {10, INPUT_DESC(keys)},       {11, INPUT_DESC(max_grad_norm)}};
ATTR_MAP(EmbeddingApplyAdamW) = {
  {"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<int64_t>())},
  {"amsgrad", ATTR_DESC(amsgrad, AnyTraits<bool>())},
  {"maximize", ATTR_DESC(maximize, AnyTraits<bool>())},
  {"mask_zero", ATTR_DESC(mask_zero, AnyTraits<bool>())},
};
OUTPUT_MAP(EmbeddingApplyAdamW) = {{0, OUTPUT_DESC(var_handle)}};
REG_ADPT_DESC(EmbeddingApplyAdamW, kNameEmbeddingApplyAdamW, ADPT_DESC(EmbeddingApplyAdam))

// EmbeddingApplyAdaGrad
INPUT_MAP(EmbeddingApplyAdaGrad) = {
  {1, INPUT_DESC(var_handle)}, {2, INPUT_DESC(lr)},          {3, INPUT_DESC(grad)},
  {4, INPUT_DESC(keys)},       {5, INPUT_DESC(global_step)},
};
ATTR_MAP(EmbeddingApplyAdaGrad) = {{"embedding_dim", ATTR_DESC(embedding_dim, AnyTraits<int64_t>())},
                                   {"mask_zero", ATTR_DESC(mask_zero, AnyTraits<bool>())}};
OUTPUT_MAP(EmbeddingApplyAdaGrad) = {{0, OUTPUT_DESC(var_handle)}};
REG_ADPT_DESC(EmbeddingApplyAdaGrad, kNameEmbeddingApplyAdaGrad, ADPT_DESC(EmbeddingApplyAdaGrad))

// EmbeddingComputeVarExport
INPUT_MAP(EmbeddingComputeVarExport) = {
  {1, INPUT_DESC(file_path)},
  {2, INPUT_DESC(ps_id)},
  {3, INPUT_DESC(table_id)},
};
ATTR_MAP(EmbeddingComputeVarExport) = {{"table_name", ATTR_DESC(table_name, AnyTraits<std::vector<std::string>>())}};
OUTPUT_MAP(EmbeddingComputeVarExport) = EMPTY_OUTPUT_MAP;
REG_ADPT_DESC(EmbeddingComputeVarExport, kNameEmbeddingComputeVarExport, ADPT_DESC(EmbeddingComputeVarExport))

// EmbeddingComputeVarImport
INPUT_MAP(EmbeddingComputeVarImport) = {
  {1, INPUT_DESC(file_path)},
  {2, INPUT_DESC(ps_id)},
  {3, INPUT_DESC(table_id)},
};
ATTR_MAP(EmbeddingComputeVarImport) = {{"table_name", ATTR_DESC(table_name, AnyTraits<std::vector<std::string>>())}};
OUTPUT_MAP(EmbeddingComputeVarImport) = EMPTY_OUTPUT_MAP;
REG_ADPT_DESC(EmbeddingComputeVarImport, kNameEmbeddingComputeVarImport, ADPT_DESC(EmbeddingComputeVarImport))
}  // namespace mindspore::transform
