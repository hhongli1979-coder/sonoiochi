/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_OP_SLICE_JSON_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_OP_SLICE_JSON_H_

#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_info.h"
#include <string>
#include <nlohmann/json.hpp>

namespace fe {
void to_json(nlohmann::json &json, const OpCalcInfo &op_calc_info);
void from_json(const nlohmann::json &json, OpCalcInfo &op_calc_info);
void to_json(nlohmann::json &json, const AxisSplitMap &axis_split_map);
void from_json(const nlohmann::json &json, AxisSplitMap &axis_split_map);
void to_json(nlohmann::json &json, const AxisReduceMap &axis_reduce_map);
void from_json(const nlohmann::json &json, AxisReduceMap &axis_reduce_map);
void to_json(nlohmann::json &json, const InputSplitInfo &input_split_info);
void from_json(const nlohmann::json &json, InputSplitInfo &input_split_info);
void to_json(nlohmann::json &json, const OutputSplitInfo &output_split_info);
void from_json(const nlohmann::json &json, OutputSplitInfo &output_split_info);
void to_json(nlohmann::json &json, const InputReduceInfo &input_reduce_info);
void from_json(const nlohmann::json &json, InputReduceInfo &input_reduce_info);
void to_json(nlohmann::json &json, const OutputReduceInfo &output_reduce_info);
void from_json(const nlohmann::json &json, OutputReduceInfo &output_reduce_info);
}  // namespace fe

namespace mindspore::kernel {
std::string OpCalcInfoToJSON(const OpCalcInfo &op_calc_info);
bool OpCalcInfoFromJSON(const std::string &op_calc_info_str, OpCalcInfo &op_calc_info);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_TBE_OP_SLICE_JSON_H_
