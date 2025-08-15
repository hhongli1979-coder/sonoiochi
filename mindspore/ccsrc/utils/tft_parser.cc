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
#include <mutex>
#include "include/common/utils/tft_parser.h"
namespace mindspore {
inline nlohmann::json ParserJson(const py::object &obj) {
  if (obj.is_none()) {
    return nullptr;
  } else if (py::isinstance<py::bool_>(obj)) {
    return obj.cast<bool>();
  } else if (py::isinstance<py::int_>(obj)) {
    return obj.cast<int64_t>();
  } else if (py::isinstance<py::float_>(obj)) {
    return obj.cast<double>();
  } else if (py::isinstance<py::str>(obj)) {
    return obj.cast<std::string>();
  } else if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj)) {
    nlohmann::json j_array = nlohmann::json::array();
    py::list list = py::cast<py::list>(py::reinterpret_borrow<py::list>(obj));
    for (size_t i = 0; i < list.size(); ++i) {
      j_array.push_back(ParserJson(list[i]));
    }
    return j_array;
  } else if (py::isinstance<py::dict>(obj)) {
    nlohmann::json j_dict = nlohmann::json::object();
    for (const auto &item : obj.attr("items")()) {
      auto pair = py::cast<std::pair<py::object, py::object>>(item);
      auto key = pair.first.cast<std::string>();
      j_dict[key] = ParserJson(pair.second);
    }
    return j_dict;
  } else {
    // unsupported type .....
    MS_LOG(EXCEPTION) << "Unsupported data type: " << obj;
  }
}

std::shared_ptr<TFTParser> TFTParser::GetInstance() {
  static std::once_flag parser_init_flag_ = {};
  static std::shared_ptr<TFTParser> inst_parser_ = nullptr;
  std::call_once(parser_init_flag_, [&]() {
    if (inst_parser_ == nullptr) {
      MS_LOG(DEBUG) << "Create new mindspore context";
      inst_parser_ = std::make_shared<TFTParser>();
    }
  });
  MS_EXCEPTION_IF_NULL(inst_parser_);
  return inst_parser_;
}

void TFTParser::RegisterConfig(const py::object &configs) { config_json_ = ParserJson(configs); }

bool TFTParser::IsEnableWatchdog() {
  static bool watchdog = CheckSupport(kWatchdog, true);
  return watchdog;
}

bool TFTParser::IsEnableSaveHcclOpStatus() {
  static bool ccae = CheckSupport(kStatusRecord, false);
  return ccae;
}

bool TFTParser::CheckSupport(const std::string &key, bool def_value) {
  if (mark_check_.count(key) != 0) {
    return mark_check_[key];
  }
  auto v = GetConfigValue<std::string>(key, "");
  MS_LOG(INFO) << "Get value of ' " << key << " ' is: " << v;
  auto ret = v == "" ? def_value : v == "1";
  mark_check_[key] = ret;
  return ret;
}
}  // namespace mindspore
