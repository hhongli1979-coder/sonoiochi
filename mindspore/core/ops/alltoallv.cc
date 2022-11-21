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

#include "ops/alltoallv.h"
#include <set>
#include <string>
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "include/common/utils/comm_manager.h"
#include "mindapi/src/helper.h"
namespace mindspore {
namespace ops {
namespace {
constexpr auto kAlltoAllvSendCounts = "sendCounts";
constexpr auto kAlltoAllvRecvCounts = "recvCounts";
void AlltoAllvCheck(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 1;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  // check group
  constexpr auto kGroup = "group";
  auto group_attr = primitive->GetAttr(kGroup);
  try {
    MS_EXCEPTION_IF_NULL(group_attr);
    (void)GetValue<std::string>(group_attr);
  } catch (const std::exception &) {
    MS_EXCEPTION(TypeError) << "For '" << prim_name << "', attr '" << kGroup << "' must be a str.";
  }
  uint32_t rank_size = 0;
  if (!CommManager::GetInstance().GetRankSize(group, &rank_size)) {
    MS_LOG(EXCEPTION) << "Get hccl rank size for group " << group << " failed.";
  }
  auto send_counts =
    CheckAndConvertUtils::CheckAttrSize(primitive, kAlltoAllvSendCounts, static_cast<size_t>(rank_size));
  auto recv_counts =
    CheckAndConvertUtils::CheckAttrSize(primitive, kAlltoAllvRecvCounts, static_cast<size_t>(rank_size));
  (void)CheckAndConvertUtils::CheckPositiveVector(kAlltoAllvSendCounts, send_counts, prim_name);
  (void)CheckAndConvertUtils::CheckPositiveVector(kAlltoAllvRecvCounts, recv_counts, prim_name);
}

abstract::BaseShapePtr AlltoAllvInferShape(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto recv_counts = primitive->GetAttr(kAlltoAllvRecvCounts);
  MS_EXCEPTION_IF_NULL(recv_counts);
  auto recv_counts_value = recv_counts->cast<ValueSequencePtr>();
  MS_EXCEPTION_IF_NULL(recv_counts_value);
  std::vector<int64_t> recv_counts_v = GetValue<std::vector<int64_t>>(recv_counts_value);
  auto recv_lens = std::accumulate(recv_counts_v.begin(), recv_counts_v.end(), 0);
  if (recv_lens == 0) {
    return std::make_shared<abstract::Shape>();
  }
  return std::make_shared<abstract::Shape>(ShapeVector{recv_lens});
}

TypePtr AlltoAllvInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  // recv type
  TypePtr recv_type = input_args[0]->BuildType();
  if (recv_type == nullptr) {
    return std::make_shared<TypeNone>();
  }
  return recv_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(AlltoAllv, BaseOperator);
AbstractBasePtr AlltoAllvInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  AlltoAllvCheck(primitive, input_args);
  auto type = AlltoAllvInferType(primitive, input_args);
  auto shape = AlltoAllvInferShape(primitive);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(AlltoAllv, prim::kPrimAllToAllv, AlltoAllvInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore