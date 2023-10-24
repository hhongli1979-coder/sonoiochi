/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_FUSION_KV_CACHE_MGR_H_
#define MINDSPORE_CORE_OPS_FUSION_KV_CACHE_MGR_H_
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore::ops {
constexpr auto kNameKVCacheMgr = "KVCacheMgr";
/// \brief Define KVCacheMgr operator prototype.
class MIND_API KVCacheMgr : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(KVCacheMgr);
  /// \brief Constructor.
  KVCacheMgr() : BaseOperator(kNameKVCacheMgr) { InitIOName({"past, cur, index"}, {"past"}); }

  /// \brief Method to init the op's attributes.
  ///
  /// \param[in] reduce, axis
  void Init(const std::string reduce, const int32_t axis);

  /// \brief Method to set reduce.
  ///
  /// \param[in] reduce.
  void set_reduce(const std::string reduce);

  /// \brief Method to get reduce.
  std::string get_reduce() const;

  /// \brief Method to set axis.
  ///
  /// \param[in] axis.
  void set_axis(const int32_t axis);

  /// \brief Method to get axis.
  int32_t get_axis() const;
};
}  // namespace mindspore::ops

#endif  // MINDSPORE_CORE_OPS_FUSION_KV_CACHE_MGR_H_
