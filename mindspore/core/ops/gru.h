/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_GRU_H_
#define MINDSPORE_CORE_OPS_GRU_H_

#include <map>
#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameGRU = "GRU";
/// \brief Applies a multi-layer gated recurrent unit (GRU) RNN to an input sequence.
class MS_CORE_API GRU : public PrimitiveC {
 public:
  /// \brief Constructor.
  GRU() : PrimitiveC(kNameGRU) {
    InitIOName({"x", "weight_input", "weight_hidden", "bias_input", "bias_hidden", "seq_length", "init_h"},
               {"output", "output_h", "update", "reset", "new", "hidden_new"});
  }
  /// \brief Destructor.
  ~GRU() = default;
  MS_DECLARE_PARENT(GRU, PrimitiveC);
  /// \brief Init.
  void Init(bool bidirectional = false, int64_t cell_depth = 1, float keep_prob = 1.0, float cell_clip = -1.0,
            int64_t num_proj = 0, bool time_major = true, bool reset_after = true, bool is_training = true,
            ActivationType activation = ActivationType::TANH, GateOrderMode gate_order = GateOrderMode::RZH);

  /// \brief Set bidirectional.
  void set_bidirectional(bool bidirectional);
  /// \brief Set cell_depth.
  void set_cell_depth(int64_t cell_depth);
  /// \brief Set keep_prob.
  void set_keep_prob(float keep_prob);
  /// \brief Set cell_clip.
  void set_cell_clip(float cell_clip);
  /// \brief Set num_proj.
  void set_num_proj(int64_t num_proj);
  /// \brief Set time_major.
  void set_time_major(bool time_major);
  /// \brief Set reset_after.
  void set_reset_after(bool reset_after);
  /// \brief Set is_training.
  void set_is_training(bool is_training);
  /// \brief Set activation.
  void set_activation(ActivationType activation);
  /// \brief Set gate_order.
  void set_gate_order(GateOrderMode gate_order);

  /// \brief Get bidirectional.
  ///
  /// \return bidirectional.
  bool get_bidirectional() const;
  /// \brief Get cell_depth.
  ///
  /// \return cell_depth.
  int64_t get_cell_depth() const;
  /// \brief Get keep_prob.
  ///
  /// \return keep_prob.
  float get_keep_prob() const;
  /// \brief Get cell_clip.
  ///
  /// \return cell_clip.
  float get_cell_clip() const;
  /// \brief Get num_proj.
  ///
  /// \return num_proj.
  int64_t get_num_proj() const;
  /// \brief Get time_major.
  ///
  /// \return time_major.
  bool get_time_major() const;
  /// \brief Get reset_after.
  ///
  /// \return reset_after.
  bool get_reset_after() const;
  /// \brief Get is_training.
  ///
  /// \return is_training.
  bool get_is_training() const;
  /// \brief Get activation.
  ///
  /// \return activation.
  ActivationType get_activation() const;
  /// \brief Get gate_order.
  ///
  /// \return gate_order.
  GateOrderMode get_gate_order() const;
};

}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_GRU_H_
