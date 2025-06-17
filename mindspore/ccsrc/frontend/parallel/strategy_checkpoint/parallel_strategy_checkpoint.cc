/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/strategy_checkpoint/parallel_strategy_checkpoint.h"
#include <pybind11/operators.h>
#include <algorithm>
#include <functional>
#include <fstream>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
#include "include/backend/distributed/collective/collective_manager.h"
#include "include/common/debug/common.h"
#include "include/common/utils/convert_utils.h"
#include "utils/file_utils.h"
#include "utils/log_adapter.h"

namespace py = pybind11;
namespace mindspore {
namespace parallel {
const uint32_t JSON_SUFFIX_LENGTH = 5;
StrategyCheckpoint &StrategyCheckpoint::GetInstance() {
  static StrategyCheckpoint instance = StrategyCheckpoint();
  if (ParallelContext::GetInstance() != nullptr) {
    instance.load_file_ = ParallelContext::GetInstance()->strategy_ckpt_load_file();
    instance.load_checkpoint_on_ = !ParallelContext::GetInstance()->strategy_ckpt_load_file().empty();
    instance.save_file_ = ParallelContext::GetInstance()->strategy_ckpt_save_file();
    instance.save_checkpoint_on_ = !ParallelContext::GetInstance()->strategy_ckpt_save_file().empty();
    instance.group_info_save_file_ = ParallelContext::GetInstance()->group_ckpt_save_file();
    instance.group_info_save_on_ = !ParallelContext::GetInstance()->group_ckpt_save_file().empty();
    instance.load_format_json_ = instance.load_file_.size() >= JSON_SUFFIX_LENGTH &&
                                 instance.load_file_.substr(instance.load_file_.size() - JSON_SUFFIX_LENGTH) == ".json";
    instance.save_format_json_ = instance.save_file_.size() >= JSON_SUFFIX_LENGTH &&
                                 instance.save_file_.substr(instance.save_file_.size() - JSON_SUFFIX_LENGTH) == ".json";
    instance.auto_op_strategy_file_ = ParallelContext::GetInstance()->strategy_json_config_file_path();
    instance.auto_op_strategy_file_type_ = ParallelContext::GetInstance()->strategy_json_config_file_type();
    instance.load_auto_op_strategy_on_ = (!ParallelContext::GetInstance()->strategy_json_config_file_path().empty()) &&
                                         (instance.auto_op_strategy_file_type_.compare("LOAD") == 0);
    instance.save_auto_op_strategy_on_ = (!ParallelContext::GetInstance()->strategy_json_config_file_path().empty()) &&
                                         (instance.auto_op_strategy_file_type_.compare("SAVE") == 0);
  }
  return instance;
}

bool StrategyCheckpoint::CheckPath(const std::string path) const {
  if (path.size() > PATH_MAX) {
    MS_LOG(ERROR) << "The checkpoit path " << path << " is too long";
    return false;
  }
  auto realpath = Common::CreatePrefixPath(path, true);
  if (!realpath.has_value()) {
    MS_LOG(ERROR) << "Get real path failed, path=" << path;
    return false;
  }
  return true;
}

bool StrategyCheckpoint::CheckPointExit(const std::string path) const {
  std::ifstream fin(path);
  if (fin) {
    return true;
  }
  return false;
}

Status StrategyCheckpoint::LoadGroupInfo(const std::string &file, GroupInfoMap *group_info_map) const {
  MS_EXCEPTION_IF_NULL(group_info_map);
  if (!CheckPath(file)) {
    MS_LOG(EXCEPTION) << "CheckPoint file in invalid";
  }
  if (!CheckPointExit(file)) {
    MS_LOG(EXCEPTION) << "CheckPoint file is not found";
  }
  straspb::ParallelGroupMap parallel_group_map;
  std::fstream input(file, std::ios::in | std::ios::binary);
  if (!parallel_group_map.ParseFromIstream(&input)) {
    MS_LOG(ERROR) << "Load strategy file failed";
    return FAILED;
  }
  input.close();

  size_t group_num = LongToSize(parallel_group_map.parallel_group_item_size());
  for (size_t i = 0; i < group_num; ++i) {
    straspb::ParallelGroupItem parallel_group_item = parallel_group_map.parallel_group_item(SizeToInt(i));
    std::string group_name = parallel_group_item.group_name();

    straspb::ParallelGroupRanks parallel_group_ranks = parallel_group_item.parallel_group_ranks();
    size_t rank_num = LongToSize(parallel_group_ranks.dim_size());
    std::vector<uint32_t> ranks;
    for (size_t j = 0; j < rank_num; ++j) {
      uint32_t rank = parallel_group_ranks.dim(SizeToInt(j));
      ranks.push_back(rank);
    }

    std::pair<std::string, std::vector<uint32_t>> group = std::make_pair(group_name, ranks);
    group_info_map->push_back(group);
  }

  return SUCCESS;
}

Status StrategyCheckpoint::Load(StrategyMap *strategy_map) {
  if (strategy_map == nullptr) {
    MS_LOG(EXCEPTION) << "Failure:strategy_map is nullptr";
  }
  if (!CheckPath(load_file_)) {
    MS_LOG(EXCEPTION) << "CheckPoint file in invalid";
  }
  if (!CheckPointExit(load_file_)) {
    MS_LOG(EXCEPTION) << "CheckPoint file is not found";
  }
  if (load_format_json_) {
    std::fstream input(load_file_, std::ios::in);
    nlohmann::json stra_ckpt_info_j;
    input >> stra_ckpt_info_j;
    strategy_checkpoint_info_.FromJson(stra_ckpt_info_j);
  } else {
    straspb::ParallelStrategyMap parallel_strategy_map;
    std::fstream input(load_file_, std::ios::in | std::ios::binary);
    if (!parallel_strategy_map.ParseFromIstream(&input)) {
      MS_LOG(ERROR) << "Load strategy file failed";
      return FAILED;
    }
    input.close();
    strategy_checkpoint_info_.from_protobuf(parallel_strategy_map);
  }
  *strategy_map = strategy_checkpoint_info_.strategy_map();
  current_stage_ = SizeToLong(strategy_checkpoint_info_.current_stage());
  return SUCCESS;
}

std::string StrategyInfo::ToString() const {
  std::ostringstream oss;
  oss << "dev_matrix = " << VectorUtils::PrintVector(dev_matrix_)
      << ", tensor_map = " << VectorUtils::PrintNestedVector(tensor_map_)
      << ", tensor_shape = " << VectorUtils::PrintVector(tensor_shape_) << ", field = " << field_
      << ", opt_weight_shard_step = " << opt_weight_shard_step_
      << ", opt_weight_shard_size = " << opt_weight_shard_size_
      << ", param_split_shape = " << VectorUtils::PrintVector(param_split_shape_)
      << ", indices_offset = " << VectorUtils::PrintVector(indices_offset_) << ", stage_id = " << stage_id_
      << ", pipeline_stages = " << pipeline_stages_ << ", rank_list = " << VectorUtils::PrintVector(rank_list_);
  return oss.str();
}

std::shared_ptr<StrategyLayout> StrategyLayout::GetInstance() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    if (layout_instance_ == nullptr) {
      MS_LOG(DEBUG) << "Create global strategy layout";
      layout_instance_ = std::make_shared<StrategyLayout>();
    }
  });
  return layout_instance_;
}

void StrategyLayout::SetParamStageIdRanks(const std::string &param_name, const int64_t &stage_id,
                                          const std::vector<int64_t> &rank_list) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto &pair = parameter_stage_ranks_map_[param_name];
  pair.first = stage_id;
  pair.second = rank_list;
}

mindspore::HashMap<std::string, std::pair<int64_t, std::vector<int64_t>>> StrategyLayout::ParamStageIdRankId() const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  return parameter_stage_ranks_map_;
}

SortedParamVec StrategyLayout::SortParamStrategy(const ParamStrategyMap &param_stra_map) const {
  SortedParamVec sorted_params;
  for (const auto &kv : param_stra_map) {
    (void)sorted_params.emplace_back(kv.first, kv.second);
  }
  enum class ParamCat { Origin, Moments, AccuGrads };
  auto make_sort_key = [](const std::string &key) -> std::tuple<std::string_view, ParamCat> {
    ParamCat cat = ParamCat::Origin;
    std::string_view base = key;
    constexpr std::string_view kMom = "moments.";
    constexpr std::string_view kGrads = "accu_grads.";
    if (base.rfind(kMom, 0) == 0) {
      cat = ParamCat::Moments;
      base.remove_prefix(kMom.size());
    } else if (base.rfind(kGrads, 0) == 0) {
      cat = ParamCat::AccuGrads;
      base.remove_prefix(kGrads.size());
    }
    return {base, cat};
  };
  std::sort(sorted_params.begin(), sorted_params.end(),
            [&](const auto &lhs, const auto &rhs) { return make_sort_key(lhs.first) < make_sort_key(rhs.first); });
  return sorted_params;
}

void StrategyLayout::SortGlobalLayout() {
  if (layout_sorted_ == true) {
    return;
  }
  std::unique_lock<std::shared_mutex> lock(mutex_);
  std::vector<std::pair<int64_t, SortedParamVec>> sorted_items;
  for (const auto &items : global_rank_stra_map_) {
    SortedParamVec inner_list = SortParamStrategy(items.second);
    (void)sorted_items.emplace_back(items.first, inner_list);
  }
  std::sort(sorted_items.begin(), sorted_items.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  global_layout_list_.clear();
  global_layout_list_.reserve(sorted_items.size());
  for (auto &item : sorted_items) {
    (void)global_layout_list_.emplace_back(std::move(item.second));
  }
  local_layout_list_.clear();
  const uint64_t device_id = distributed::collective::CollectiveManager::instance()->local_rank_id();
  (void)local_layout_list_.emplace_back(global_layout_list_[device_id]);
  layout_sorted_ = true;
}

void StrategyLayout::EnsureSorted() const {
  if (!layout_sorted_) {
    const_cast<StrategyLayout *>(this)->SortGlobalLayout();
  }
}

std::string StrategyLayout::DebugString(const SortedRankParamVec &layout) const {
  EnsureSorted();
  std::shared_lock<std::shared_mutex> lock(mutex_);
  std::stringstream ss;
  ss << "\n";
  for (size_t i = 0; i < layout.size(); ++i) {
    ss << "  rank " << i << ": {\n";
    const auto inner_list = layout.at(i);
    for (const auto &item : inner_list) {
      ss << "    " << item.first << ": { " << item.second.ToString() << " };\n";
    }
    ss << "  }\n";
  }
  return ss.str();
}

py::dict StrategyLayout::ConvertLayoutToPyDict(const SortedRankParamVec &layout) const {
  EnsureSorted();
  std::shared_lock<std::shared_mutex> lock(mutex_);
  py::dict result;
  uint32_t rank_id = 0;
  for (const auto &inner_list : layout) {
    py::dict param_dict;
    for (const auto &param_entry : inner_list) {
      param_dict[param_entry.first.c_str()] = param_entry.second;
    }
    result[py::int_(rank_id++)] = param_dict;
  }
  return result;
}

void StrategyLayout::set_global_layout(uint32_t rank_id, const ParamStrategyMap &param_map) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto &entry = global_rank_stra_map_[rank_id];
  for (const auto &kv : param_map) {
    entry[kv.first] = kv.second;
  }
  layout_sorted_ = false;
}

py::dict StrategyLayout::global_layout() const { return ConvertLayoutToPyDict(global_layout_list_); }

py::dict StrategyLayout::local_layout() const { return ConvertLayoutToPyDict(local_layout_list_); }

std::string StrategyLayout::GlobalLayoutDebugString() const { return DebugString(global_layout_list_); }

std::string StrategyLayout::LocalLayoutDebugString() const { return DebugString(local_layout_list_); }

static inline std::string_view StripKnownPrefix(std::string_view name) {
  constexpr std::string_view kAccu = "accu_grads.";
  constexpr std::string_view kMom = "moments.";
  if (name.rfind(kAccu, 0) == 0) {
    return name.substr(kAccu.size());
  }
  if (name.rfind(kMom, 0) == 0) {
    return name.substr(kMom.size());
  }
  return name;
}

std::optional<std::reference_wrapper<const std::pair<int64_t, std::vector<int64_t>>>> MatchParamBySuffix(
  const std::string &param_full_name,
  const mindspore::HashMap<std::string, std::pair<int64_t, std::vector<int64_t>>> &param_map) {
  std::string_view stripped = param_full_name;
  const auto &is_pp_interleave = ParallelContext::GetInstance()->pipeline_interleave();
  if (is_pp_interleave) {
    stripped = StripKnownPrefix(param_full_name);
  }
  for (const auto &kv : param_map) {
    const std::string &key = kv.first;
    if (stripped.size() == key.size() && stripped.compare(key) == 0) {
      return kv.second;
    }
  }
  return std::nullopt;
}

void StrategyCheckpoint::SaveStrategyParamLayout() {
  const straspb::ParallelStrategyMap parallel_strategy_map = strategy_checkpoint_info_.to_protobuf();
  if (parallel_strategy_map.parallel_layout_item().empty()) {
    MS_LOG(WARNING)
      << "The network parameter is None. The possible reason is that the network parameter is empty or in "
         "'stand_alone' or 'data_parallel' mode. The current parallel mode is "
      << parallel::ParallelContext::GetInstance()->parallel_mode();
    const uint64_t device_id = distributed::collective::CollectiveManager::instance()->local_rank_id();
    ParamStrategyMap dummy;
    StrategyLayout::GetInstance()->set_global_layout(device_id, dummy);
  }

  const auto &is_pp_interleave = ParallelContext::GetInstance()->pipeline_interleave();
  const auto &pipeline_stages = ParallelContext::GetInstance()->pipeline_stage_split_num();
  if (!is_pp_interleave && pipeline_stages > 1) {
    MS_LOG(WARNING) << "When the training scenario lacks @lazy_inline, or in the predict scenario, the parameter "
                       "information of pipeline parallel cannot be obtained.";
    const uint64_t device_id = distributed::collective::CollectiveManager::instance()->local_rank_id();
    ParamStrategyMap dummy;
    StrategyLayout::GetInstance()->set_global_layout(device_id, dummy);
    StrategyLayout::GetInstance()->SetLayoutSaved(true);
    return;
  }

  const auto &param_stage_rank_map = StrategyLayout::GetInstance()->ParamStageIdRankId();
  for (const auto item : parallel_strategy_map.parallel_layout_item()) {
    const std::string &param_name = item.param_name();
    const auto &layouts = item.parallel_layouts();
    auto param_pair = MatchParamBySuffix(param_name, param_stage_rank_map);
    if (!param_pair.has_value()) {
      MS_LOG(EXCEPTION) << "No matching parameter name found for " << param_name;
    }
    const auto &[stage_id, rank_list] = param_pair.value().get();
    StrategyInfo stra;
    for (auto dev_dim : layouts.dev_matrix(0).dim()) {
      stra.set_dev_matrix(dev_dim);
    }
    if (layouts.tensor_map_size() == 1) {
      const auto &tensor_map_vec = layouts.tensor_map(0);
      for (int i = 0; i < tensor_map_vec.dim_size(); ++i) {
        stra.set_tensor_map({LongToInt(tensor_map_vec.dim(i))});
      }
    } else {
      for (const auto &tensor_map_vec : layouts.tensor_map()) {
        std::vector<int64_t> one_map(tensor_map_vec.dim().size());
        std::transform(tensor_map_vec.dim().begin(), tensor_map_vec.dim().end(), one_map.begin(), LongToInt);
        stra.set_tensor_map(one_map);
      }
    }
    stra.set_field(layouts.field());
    stra.set_opt_weight_shard_step(layouts.opt_weight_shard_step());
    stra.set_opt_weight_shard_size(layouts.opt_weight_shard_size());
    if (layouts.param_split_shape_size() > 0 && layouts.indices_offset_size() > 0) {
      for (auto split_dim : layouts.param_split_shape(0).dim()) {
        stra.set_param_split_shape(LongToInt(split_dim));
      }
      for (auto offset_dim : layouts.indices_offset(0).dim()) {
        stra.set_indices_offset(LongToInt(offset_dim));
      }
      if (stra.param_split_shape().size() != stra.indices_offset().size()) {
        MS_LOG(EXCEPTION) << "param_split_shape size != indices_offset size for " << param_name;
      }
    }
    stra.set_stage_id(stage_id);
    stra.set_pipeline_stages(pipeline_stages);
    stra.set_rank_list(rank_list);
    ParamStrategyMap one_param_map;
    one_param_map[param_name] = stra;
    for (auto dev_id : rank_list) {
      StrategyLayout::GetInstance()->set_global_layout(dev_id, one_param_map);
    }
    if (stra.tensor_map().size() > 1) {
      MS_LOG(DEBUG) << "[Multi-slice] Param: " << param_name
                    << ", tensor_map = " << VectorUtils::PrintNestedVector(stra.tensor_map());
    }
  }
  MS_LOG(INFO) << "Global layout: " << StrategyLayout::GetInstance()->GlobalLayoutDebugString();
  MS_LOG(INFO) << "Local  layout: " << StrategyLayout::GetInstance()->LocalLayoutDebugString();
  StrategyLayout::GetInstance()->SetLayoutSaved(true);
}

Status StrategyCheckpoint::Save(const StrategyMap &strategy_map, const TensorInfoMap &tensor_info_map,
                                const ManualShapeMap &manual_shape_map) {
  strategy_checkpoint_info_.Init(strategy_map, tensor_info_map, manual_shape_map, ++current_stage_);
  bool isInit = StrategyLayout::GetInstance()->LayoutSaved();
  if (!isInit) {
    StrategyCheckpoint::GetInstance().SaveStrategyParamLayout();
  }

  if (!StrategyCheckpoint::GetInstance().SaveCheckPointOn()) {
    MS_LOG(INFO) << "Strategy checkpoint is not saved";
    return SUCCESS;
  }

  if (!CheckPath(save_file_)) {
    MS_LOG(EXCEPTION) << "CheckPoint file in invalid";
  }

  if (save_format_json_) {
    auto stra_ckpt_info_j = strategy_checkpoint_info_.to_json();
    std::fstream output(save_file_, std::ios::out);
    stra_ckpt_info_j >> output;
    output.close();
  } else {
    auto parallel_strategy_map = strategy_checkpoint_info_.to_protobuf();
    std::fstream output(save_file_, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!parallel_strategy_map.SerializeToOstream(&output)) {
      MS_LOG(ERROR) << "Save strategy file failed";
      return FAILED;
    }
    output.close();
  }

  ChangeFileMode(save_file_, S_IRUSR | S_IWUSR);
  return SUCCESS;
}

Status StrategyCheckpoint::SaveGroupInfo(const GroupInfoMap &group_info_map, const RankList &restore_rank_list) {
  straspb::ParallelGroupMap parallel_group_map;
  for (auto &group : group_info_map) {
    straspb::ParallelGroupItem *parallel_group_item = parallel_group_map.add_parallel_group_item();
    MS_EXCEPTION_IF_NULL(parallel_group_item);
    parallel_group_item->set_group_name(group.first);
    straspb::ParallelGroupRanks *parallel_group_ranks = parallel_group_item->mutable_parallel_group_ranks();
    MS_EXCEPTION_IF_NULL(parallel_group_ranks);
    for (auto &rank : group.second) {
      parallel_group_ranks->add_dim(rank);
    }
  }
  straspb::ParallelGroupRanks *ckpt_restore_rank_list = parallel_group_map.mutable_ckpt_restore_rank_list();
  for (auto &restore_rank : restore_rank_list) {
    ckpt_restore_rank_list->add_dim(static_cast<uint32_t>(LongToSize(restore_rank)));
  }

  if (!CheckPath(group_info_save_file_)) {
    MS_LOG(EXCEPTION) << "CheckPoint file in invalid";
  }
  std::fstream output(group_info_save_file_, std::ios::out | std::ios::trunc | std::ios::binary);
  if (!parallel_group_map.SerializeToOstream(&output)) {
    MS_LOG(ERROR) << "Save strategy file failed";
    return FAILED;
  }
  output.close();
  ChangeFileMode(group_info_save_file_, S_IRUSR | S_IWUSR);
  return SUCCESS;
}

Status StrategyCheckpoint::LoadAutoOpStrategy(StrategyMap *strategy_map, StrategyMap *out_strategy_map,
                                              TensorLayoutValueMap *tensor_layout_map,
                                              TensorLayoutValueMap *out_tensor_layout_map,
                                              TensorLayoutValueMap *tensor_layout_newshape_map,
                                              TensorLayoutValueMap *out_tensor_layout_newshape_map) {
  if (strategy_map == nullptr) {
    MS_LOG(WARNING) << "Failure:strategy_map is nullptr";
    return FAILED;
  }
  if (!CheckPath(auto_op_strategy_file_)) {
    MS_LOG(WARNING) << "Op strategy json path is invalid";
    return FAILED;
  }
  if (!CheckPointExit(auto_op_strategy_file_)) {
    MS_LOG(WARNING) << "Op strategy json file is not found";
    return FAILED;
  }
  std::fstream input(auto_op_strategy_file_, std::ios::in);
  nlohmann::json stra_ckpt_info_j;
  input >> stra_ckpt_info_j;
  strategy_json_info_.FromJson(stra_ckpt_info_j);
  *strategy_map = strategy_json_info_.strategy_map();
  *out_strategy_map = strategy_json_info_.out_strategy_map();
  *tensor_layout_map = strategy_json_info_.tensor_layout_map();
  *out_tensor_layout_map = strategy_json_info_.out_tensor_layout_map();
  *tensor_layout_newshape_map = strategy_json_info_.tensor_layout_newshape_map();
  *out_tensor_layout_newshape_map = strategy_json_info_.out_tensor_layout_newshape_map();
  return SUCCESS;
}

Status StrategyCheckpoint::SaveAutoOpStrategy(const StrategyMap &strategy_map, const StrategyMap &out_strategy_map,
                                              const TensorLayoutValueMap &tensor_layout_map,
                                              const TensorLayoutValueMap &out_tensor_layout_map,
                                              const TensorLayoutValueMap &tensor_layout_newshape_map,
                                              const TensorLayoutValueMap &out_tensor_layout_newshape_map) {
  if (!CheckPath(auto_op_strategy_file_)) {
    MS_LOG(EXCEPTION) << "CheckPoint file is invalid";
  }
  strategy_json_info_.Init(strategy_map, out_strategy_map, tensor_layout_map, out_tensor_layout_map,
                           tensor_layout_newshape_map, out_tensor_layout_newshape_map, 0);
  auto stra_ckpt_info_j = strategy_json_info_.to_json();
  std::fstream output(auto_op_strategy_file_, std::ios::out);
  stra_ckpt_info_j >> output;
  output.close();

  ChangeFileMode(auto_op_strategy_file_, S_IRUSR | S_IWUSR);
  return SUCCESS;
}
}  // namespace parallel
}  // namespace mindspore
