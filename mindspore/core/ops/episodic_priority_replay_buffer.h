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
 * limitations under the License.MINDSPORE_CORE_OPS_PRIORITY_REPLAY_BUFFER_H_
 */

#ifndef MINDSPORE_CORE_OPS_EPISODE_PRIORITY_REPLAY_BUFFER_H_
#define MINDSPORE_CORE_OPS_EPISODE_PRIORITY_REPLAY_BUFFER_H_
#include <memory>
#include <vector>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "mindapi/ir/common.h"
#include "ir/dtype/type.h"

namespace mindspore {
namespace ops {
constexpr auto kNameEpisodicPriorityReplayBufferCreate = "EpisodicPriorityReplayBufferCreate";
constexpr auto kNameEpisodicPriorityReplayBufferCreateNewEpisode = "EpisodicPriorityReplayBufferCreateNewEpisode";
constexpr auto kNameEpisodicPriorityReplayBufferPush = "EpisodicPriorityReplayBufferPush";
constexpr auto kNameEpisodicPriorityReplayBufferSample = "EpisodicPriorityReplayBufferSample";
constexpr auto kNameEpisodicPriorityReplayBufferStepUpdate = "EpisodicPriorityReplayBufferStepUpdate";
constexpr auto kNameEpisodicPriorityReplayBufferEpisodeUpdate = "EpisodicPriorityReplayBufferEpisodeUpdate";
constexpr auto kNameEpisodicPriorityReplayBufferDestroy = "EpisodicPriorityReplayBufferDestroy";

class MIND_API EpisodicPriorityReplayBufferCreate : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferCreate);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferCreate() : BaseOperator(kNameEpisodicPriorityReplayBufferCreate) {
    InitIOName({}, {"handle"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferCreate for the
  /// inputs.
  void Init(const int64_t &capacity, const int64_t &sequence_length, const float &episode_alpha,
            const float &step_alpha, const std::vector<std::vector<int64_t>> &shapes, const std::vector<TypePtr> &types,
            const int64_t &seed0, const int64_t &seed1);

  void set_capacity(const int64_t &capacity);
  void set_sequence_length(const int64_t &sequence_length);
  void set_episode_alpha(const float &episode_alpha);
  void set_step_alpha(const float &step_alpha);
  void set_shapes(const std::vector<std::vector<int64_t>> &shapes);
  void set_types(const std::vector<TypePtr> &types);
  void set_schema(const std::vector<int64_t> &schema);
  void set_seed0(const int64_t &seed0);
  void set_seed1(const int64_t &seed1);

  int64_t get_capacity() const;
  int64_t get_sequence_length() const;
  float get_episode_alpha() const;
  float get_step_alpha() const;
  std::vector<std::vector<int64_t>> get_shapes() const;
  std::vector<TypePtr> get_types() const;
  std::vector<int64_t> get_schema() const;
  int64_t get_seed0() const;
  int64_t get_seed1() const;
};

class MIND_API EpisodicPriorityReplayBufferCreateNewEpisode : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferCreateNewEpisode);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferCreateNewEpisode() : BaseOperator(kNameEpisodicPriorityReplayBufferCreateNewEpisode) {
    InitIOName({}, {"episode_id"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref
  /// mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferCreateNewEpisode for the inputs.
  void Init(const int64_t &handle);

  void set_handle(const int64_t &handle);
  int64_t get_handle() const;
};

class MIND_API EpisodicPriorityReplayBufferPush : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferPush);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferPush() : BaseOperator(kNameEpisodicPriorityReplayBufferPush) {
    InitIOName(
      {
        "episode_id",
        "step_priority",
        "step_transition",
      },
      {"step_id"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferPush for the
  /// inputs.
  void Init(const int64_t &handle);
  void set_handle(const int64_t &handle);
  int64_t get_handle() const;
};

class MIND_API EpisodicPriorityReplayBufferSample : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferSample);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferSample() : BaseOperator(kNameEpisodicPriorityReplayBufferSample) {
    InitIOName({"beta"}, {"ids", "step_weights", "transitions"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferSample for the
  /// inputs.
  void Init(const int64_t &handle, const int64_t &batch_size, const int64_t &num_steps, const bool &continuous,
            const float &padding, const std::vector<std::vector<int64_t>> &shapes, const std::vector<TypePtr> &types);

  void set_handle(const int64_t &handle);
  void set_batch_size(const int64_t &batch_size);
  void set_num_steps(const int64_t &num_steps);
  void set_continuous(const bool &continuous);
  void set_padding(const float &padding);
  void set_shapes(const std::vector<std::vector<int64_t>> &shapes);
  void set_types(const std::vector<TypePtr> &types);
  void set_schema(const std::vector<int64_t> &schama);

  int64_t get_handle() const;
  int64_t get_batch_size() const;
  int64_t get_num_steps() const;
  bool get_continuous() const;
  float get_padding() const;
  std::vector<std::vector<int64_t>> get_shapes() const;
  std::vector<TypePtr> get_types() const;
  std::vector<int64_t> get_schema() const;
};

class MIND_API EpisodicPriorityReplayBufferStepUpdate : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferStepUpdate);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferStepUpdate() : BaseOperator(kNameEpisodicPriorityReplayBufferStepUpdate) {
    InitIOName({"step_ids", "steps_priorities"}, {"handle"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferStepUpdate
  /// for the inputs.
  void Init(const int64_t &handle);
  void set_handle(const int64_t &handle);
  int64_t get_handle() const;
};

class MIND_API EpisodicPriorityReplayBufferEpisodeUpdate : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferEpisodeUpdate);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferEpisodeUpdate() : BaseOperator(kNameEpisodicPriorityReplayBufferEpisodeUpdate) {
    InitIOName({"episode_id"}, {"handle"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferEpisodeUpdate
  /// for the inputs.
  void Init(const int64_t &handle);
  void set_handle(const int64_t &handle);
  int64_t get_handle() const;
};

class MIND_API EpisodicPriorityReplayBufferDestroy : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(EpisodicPriorityReplayBufferDestroy);
  /// \brief Constructor.
  EpisodicPriorityReplayBufferDestroy() : BaseOperator(kNameEpisodicPriorityReplayBufferDestroy) {
    InitIOName({"handle"}, {"handle"});
  }
  /// \brief Init.
  /// Refer to the parameters of python API @ref mindspore.ops._rl_inner_ops.EpisodicPriorityReplayBufferStepUpdate for
  /// the inputs.
  void Init(const int64_t &handle);

  void set_handle(const int64_t &handle);
  int64_t get_handle() const;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_EPISODE_PRIORITY_REPLAY_BUFFER_H_
