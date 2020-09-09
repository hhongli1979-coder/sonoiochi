/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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
#include "debug/debug_services.h"
namespace mindspore {

DebugServices::DebugServices() {
  tensor_loader_ = new TensorLoader();
  uint32_t iter_num = -1;
  tensor_loader_->set_iter_num(iter_num);
}

DebugServices::DebugServices(const DebugServices &other) {
  tensor_loader_ = other.tensor_loader_;
  watchpoint_table = other.watchpoint_table;
}

DebugServices &DebugServices::operator=(const DebugServices &other) {
  if (this != &other) {
    tensor_loader_ = other.tensor_loader_;
    watchpoint_table = other.watchpoint_table;
  }
  return *this;
}

DebugServices::~DebugServices() { delete tensor_loader_; }

void DebugServices::AddWatchpoint(unsigned int id, unsigned int watch_condition, float parameter,
                                  const std::vector<std::tuple<std::string, bool>> &check_node_list) {
  std::lock_guard<std::mutex> lg(lock_);

  watchpoint_t watchpoint_item;

  watchpoint_item.id = id;

  if (watch_condition == 0) {
    watchpoint_item.conditions.nan.enabled = true;
  } else if (watch_condition == 1) {
    watchpoint_item.conditions.inf.enabled = true;
    watchpoint_item.conditions.neg_inf.enabled = true;
  } else if (watch_condition == 2) {
    watchpoint_item.conditions.overflow.enabled = true;
  } else if (watch_condition == 3) {
    watchpoint_item.conditions.max_gt.enabled = true;
    watchpoint_item.conditions.max_gt.parameter = parameter;
  } else if (watch_condition == 4) {
    watchpoint_item.conditions.max_lt.enabled = true;
    watchpoint_item.conditions.max_lt.parameter = parameter;
  } else if (watch_condition == 5) {
    watchpoint_item.conditions.min_gt.enabled = true;
    watchpoint_item.conditions.min_gt.parameter = parameter;
  } else if (watch_condition == 6) {
    watchpoint_item.conditions.min_lt.enabled = true;
    watchpoint_item.conditions.min_lt.parameter = parameter;
  } else if (watch_condition == 7) {
    watchpoint_item.conditions.max_min_gt.enabled = true;
    watchpoint_item.conditions.max_min_gt.parameter = parameter;
  } else if (watch_condition == 8) {
    watchpoint_item.conditions.max_min_lt.enabled = true;
    watchpoint_item.conditions.max_min_lt.parameter = parameter;
  } else if (watch_condition == 9) {
    watchpoint_item.conditions.mean_gt.enabled = true;
    watchpoint_item.conditions.mean_gt.parameter = parameter;
  } else if (watch_condition == 10) {
    watchpoint_item.conditions.mean_lt.enabled = true;
    watchpoint_item.conditions.mean_lt.parameter = parameter;
  } else if (watch_condition == 11) {
    watchpoint_item.conditions.sd_gt.enabled = true;
    watchpoint_item.conditions.sd_gt.parameter = parameter;
  } else if (watch_condition == 12) {
    watchpoint_item.conditions.sd_lt.enabled = true;
    watchpoint_item.conditions.sd_lt.parameter = parameter;
  }
  watchpoint_item.check_node_list = check_node_list;
  watchpoint_table[id] = watchpoint_item;
}

void DebugServices::RemoveWatchpoint(unsigned int id) {
  std::lock_guard<std::mutex> lg(lock_);
  watchpoint_table.erase(id);
}
template <typename T>
DebugServices::tensor_stats DebugServices::SummarizeTensor(const T *start, unsigned int n, bool need_min_max,
                                                           bool need_inf_nan, bool need_mean_sd) {
  tensor_stats stats;
  for (unsigned int i = 0; i < n; ++i) {
    auto val = static_cast<double>(start[i]);
    if (need_inf_nan) {
      stats.has_nan = stats.has_nan || Eigen::numext::isnan(val);
      stats.has_inf = stats.has_inf || Eigen::numext::isinf(val);
    }

    if (stats.has_inf && stats.has_nan) {
      // other statistics don't make sense in this case
      break;
    }

    if (need_min_max) {
      stats.min = Eigen::numext::mini(stats.min, val);
      stats.max = Eigen::numext::maxi(stats.max, val);
    }

    if (need_mean_sd) {
      // for mean and sd calculation see
      // https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm
      double delta = (double)val - stats.mean;
      stats.mean += delta / (i + 1);
      stats.m2 += delta * ((double)val - stats.mean);
    }
  }
  stats.n = n;
  return stats;
}

void DebugServices::CheckWatchpoints(std::vector<std::string> *name, std::vector<std::string> *slot,
                                     std::vector<int> *condition, std::vector<unsigned int> *watchpoint_id,
                                     const std::vector<std::string> &op_overflows,
                                     const std::vector<std::shared_ptr<TensorData>> &tensor_list) {
  std::lock_guard<std::mutex> lg(lock_);
  if (watchpoint_table.empty()) {
    return;
  }

  for (const auto &tensor : tensor_list) {
    const auto tensor_name = tensor->GetName();
    const auto tensor_name_no_slot = tensor_name.substr(0, tensor_name.find_first_of(':'));
    const auto tensor_slot = std::to_string(tensor->GetSlot());
    mindspore::tensor::TensorPtr tensor_ptr = tensor->GetTensor();
    int tensor_dtype = tensor_ptr->data_type_c();
    std::unordered_map<unsigned int, watchpoint_t> watchpoints_to_check_table;
    bool min_max_enabled = false;
    bool mean_sd_enabled = false;
    bool inf_nan_enabled = false;
    for (auto w_table_item : watchpoint_table) {
      auto wp = std::get<1>(w_table_item);
      if (wp.IsNodeIncluded(tensor_name_no_slot)) {
        min_max_enabled |= wp.conditions.min_max_enabled();
        mean_sd_enabled |= wp.conditions.mean_sd_enabled();
        inf_nan_enabled |= wp.conditions.inf_nan_enabled();
        watchpoints_to_check_table[w_table_item.second.id] = w_table_item.second;
      }
    }
    tensor_stats stats;
    if (min_max_enabled || mean_sd_enabled || inf_nan_enabled) {
      switch (tensor_dtype) {
        case kNumberTypeUInt8: {
          auto start_addr = reinterpret_cast<uint8_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(uint8_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeInt8: {
          auto start_addr = reinterpret_cast<int8_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(int8_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeUInt16: {
          auto start_addr = reinterpret_cast<uint16_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(uint16_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeInt16: {
          auto start_addr = reinterpret_cast<int16_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(int16_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeUInt32: {
          auto start_addr = reinterpret_cast<uint32_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(uint32_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeInt32:
        case kNumberTypeInt: {
          auto start_addr = reinterpret_cast<int32_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(int32_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeUInt64: {
          auto start_addr = reinterpret_cast<uint64_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(uint64_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeInt64: {
          auto start_addr = reinterpret_cast<int64_t *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(int64_t);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeFloat16: {
          auto start_addr = reinterpret_cast<float16 *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(float16);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeFloat32:
        case kNumberTypeFloat: {
          auto start_addr = reinterpret_cast<float *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(float);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        case kNumberTypeFloat64: {
          auto start_addr = reinterpret_cast<double *>(tensor_ptr->data_c());
          unsigned int num_elements = (tensor_ptr->data().nbytes()) / sizeof(double);
          stats = SummarizeTensor(start_addr, num_elements, min_max_enabled, inf_nan_enabled, mean_sd_enabled);
          HandleWatchpointHits(name, slot, condition, watchpoint_id, tensor_name,
                               &watchpoints_to_check_table, tensor_slot, stats, op_overflows);
          break;
        }
        default: break;
      }
    }
  }
}

void DebugServices::HandleWatchpointHits(std::vector<std::string> *name, std::vector<std::string> *slot,
                                         std::vector<int> *condition, std::vector<unsigned int> *watchpoint_id,
                                         const std::string& current_tensor_name,
                                         std::unordered_map<unsigned int, watchpoint_t> *watchpoints_to_check_table,
                                         const std::string& tensor_slot, tensor_stats stats, const std::vector<std::string> &op_overflows) {
  MS_LOG(ERROR) << "MIN: " << stats.min;
  MS_LOG(ERROR) << "MAX: " << stats.max;
  MS_LOG(ERROR) << "MEAN: " << stats.getMean();
  MS_LOG(ERROR) << "SD: " << stats.getStandardDeviation();
  MS_LOG(ERROR) << "HAS INF: " << stats.has_inf;
  MS_LOG(ERROR) << "HAS NAN: " << stats.has_nan;

  const auto tensor_name_no_slot = current_tensor_name.substr(0, current_tensor_name.find_first_of(':'));
  std::vector<unsigned int> hit_encountered;
  for (auto &it : *watchpoints_to_check_table) {
    auto wp_conditions = it.second.conditions;
    auto wp_id = it.second.id;

    if ((wp_conditions.inf.enabled || wp_conditions.neg_inf.enabled)) {
      if (stats.has_inf) hit_encountered.push_back(wp_id);
    } else if (wp_conditions.nan.enabled) {
      if (stats.has_nan) hit_encountered.push_back(wp_id);
    } else if (wp_conditions.overflow.enabled) {
      if (std::find(op_overflows.begin(), op_overflows.end(), tensor_name_no_slot) != op_overflows.end())
        hit_encountered.push_back(wp_id);
    } else if (wp_conditions.max_gt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check MAX GREATER THAN watchpoint";
      } else if (stats.max > wp_conditions.max_gt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.max_lt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check MAX LESS THAN watchpoint";
      } else if (stats.max < wp_conditions.max_lt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.min_gt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check MIN GREATER THAN watchpoint";
      } else if (stats.min > wp_conditions.min_gt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.min_lt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check MIN LESS THAN watchpoint";
      } else if (stats.min < wp_conditions.min_lt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.mean_gt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check MEAN GREATER THAN watchpoint";
      } else if (stats.getMean() > wp_conditions.mean_gt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.mean_lt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check MEAN LESS THAN watchpoint";
      } else if (stats.getMean() < wp_conditions.mean_lt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.sd_gt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING)
            << "NaN or/and INF present in tensor. Cannot check STANDARD DEVIATION GREATER THAN watchpoint";
      } else if (stats.getStandardDeviation() > wp_conditions.sd_gt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.sd_lt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check STANDARD DEVIATION LESS THAN watchpoint";
      } else if (stats.getStandardDeviation() < wp_conditions.sd_lt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.max_min_gt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check (MAX - MIN) GREATER THAN watchpoint";
      } else if (stats.max - stats.min > wp_conditions.max_min_gt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    } else if (wp_conditions.max_min_lt.enabled) {
      if (stats.has_nan || stats.has_inf) {
        MS_LOG(WARNING) << "NaN or/and INF present in tensor. Cannot check (MAX - MIN) LESS THAN watchpoint";
      } else if (stats.max - stats.min < wp_conditions.max_min_lt.parameter) {
        hit_encountered.push_back(wp_id);
      }
    }
  }

  for (auto it_hit_id = hit_encountered.begin(); it_hit_id != hit_encountered.end(); ++it_hit_id) {
    if (watchpoint_table.find(*it_hit_id) != watchpoint_table.end()) {
      std::string name_no_slot = current_tensor_name.substr(0, current_tensor_name.find_first_of(':'));
      name->push_back(name_no_slot);
      slot->push_back(tensor_slot);

      int condition_item = -1;
      if (watchpoint_table[*it_hit_id].conditions.nan.enabled) {
        condition_item = 0;
      } else if (watchpoint_table[*it_hit_id].conditions.inf.enabled ||
                 watchpoint_table[*it_hit_id].conditions.neg_inf.enabled) {
        condition_item = 1;
      } else if (watchpoint_table[*it_hit_id].conditions.overflow.enabled) {
        condition_item = 2;
      }
      condition->push_back(condition_item);
      watchpoint_id->push_back(*it_hit_id);
    }
    watchpoints_to_check_table->erase(*it_hit_id);
  }
}

void DebugServices::ReadNodesTensors(std::vector<std::string> name, std::vector<std::string> *ret_name,
                                     std::vector<char *> *data_ptr, std::vector<unsigned int> *data_size,
                                     std::vector<TypePtr> *dtype, std::vector<std::vector<int>> *shape) {
  std::vector<std::tuple<std::string, std::shared_ptr<TensorData>>> result_list;
  tensor_loader_->SearchTensors(name, &result_list);

  for (auto result : result_list) {
    if (!std::get<1>(result)) {
      continue;
    }
    ret_name->push_back(std::get<0>(result));
    data_ptr->push_back(reinterpret_cast<char *>(std::get<1>(result)->GetTensor()->data_c()));
    data_size->push_back(std::get<1>(result)->GetTensor()->data().nbytes());
    dtype->push_back(std::get<1>(result)->GetTensor()->Dtype());
    shape->push_back(std::get<1>(result)->GetTensor()->shape());
  }
}

bool DebugServices::IsWatchPoint(std::string kernel_name,
                                 std::unordered_map<unsigned int, watchpoint_t> watchpoint_table) {
  bool ret = false;
  for (auto w_table_item : watchpoint_table) {
    auto check_node_list = std::get<1>(w_table_item).check_node_list;
    for (auto check_node : check_node_list) {
      std::string w_name = std::get<0>(check_node);
      bool w_type = std::get<1>(check_node);
      if ((w_type == true &&
           ((kernel_name.find(w_name) != string::npos && kernel_name.rfind(w_name, 0) == 0) || w_name == "*")) ||
          (w_type == false && kernel_name == w_name)) {
        ret = true;
        return ret;
      }
    }
  }
  return ret;
}

TensorLoader *DebugServices::tensor_loader() const { return tensor_loader_; }
std::unordered_map<unsigned int, DebugServices::watchpoint_t> DebugServices::GetWatchpointTable() {
  return watchpoint_table;
}

}  // namespace mindspore
