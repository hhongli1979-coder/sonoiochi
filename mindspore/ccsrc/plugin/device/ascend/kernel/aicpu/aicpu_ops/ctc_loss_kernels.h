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

#ifndef _AICPU_OPS_CTC_LOSS_KERNELS_H
#define _AICPU_OPS_CTC_LOSS_KERNELS_H

#include <limits>
#include "common/kernel_base.h"
#include "common/kernel_errcode.h"
#include "common/kernel_log.h"
#include "Eigen/Core"
#include "ctc_loss_calculator.h"
#include "common/sparse_tensor.h"
#include "common/types.h"
#include "proto/node_def.pb.h"
#include "proto/attr.pb.h"

namespace aicpu {
class CTCLossKernel : public KernelBase {
 public:
  explicit CTCLossKernel() : KernelBase("CTCLoss") {}

 protected:
  uint32_t ParseKernelParam() override;
  uint32_t DoCompute() override;

 private:
  int64_t max_time;
  int64_t batch_size;
  int64_t num_classes;

  int64_t indices_len;
  int64_t indices_width;

  int64_t values_len;

  int64_t seq_len_len;

  bool preprocess_collapse_repeated_;
  bool ctc_merge_repeated_;
  bool ignore_longer_outputs_than_inputs_;

  ::aicpuops::DataType input_dtype_;

  template <typename T>
  uint32_t CalCTCLoss() {
    typedef Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> > InputMap;
    typedef Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> > OutputMap;

    // input
    Tensor_t inputs(io_addrs_[0], {max_time, batch_size, num_classes});
    Tensor_t labels_indices(io_addrs_[1], {indices_len, indices_width});
    Tensor_t labels_values(io_addrs_[2], {values_len});
    Tensor_t seq_len(io_addrs_[3], {seq_len_len});
    // output
    Tensor_t loss(io_addrs_[4], {seq_len_len});
    Tensor_t gradient(io_addrs_[5], {max_time, batch_size, num_classes});

    auto seq_len_t = seq_len.vec<int32_t>();

    // Figure out the maximum label length to use as sparse tensor dimension.
    auto labels_indices_t = labels_indices.matrix<int64_t>();
    int64_t max_label_len = 0;
    for (int64_t i = 0; i < labels_indices.dim_size(0); i++) {
      max_label_len = std::max(max_label_len, labels_indices_t(i, 1) + 1);
    }

    std::vector<int64_t> labels_shape{batch_size, max_label_len};
    std::vector<int64_t> order{0, 1};
    SparseTensor labels_sp;
    SparseTensor::Create(labels_indices, labels_values, labels_shape, order, &labels_sp);

    typename ctc::CTCLossCalculator<T>::LabelSequences labels_t(batch_size);
    for (const auto &g : labels_sp.group({0})) {  // iterate by batch
      const int64_t batch_indices = g.group()[0];
      if (batch_indices < 0 || batch_indices >= batch_size) {
        AICPU_LOGE("batch_indeces %d ", batch_indices, " must > 0 and < batch_size");
        return kAicpuKernelStateInternalError;
      }
      auto values = g.values<int32_t>();
      std::vector<int> *b_values = &labels_t[batch_indices];
      b_values->resize(values.size());
      for (int i = 0; i < values.size(); ++i) (*b_values)[i] = values(i);
    }
    if (batch_size != static_cast<int64_t>(labels_t.size())) {
      AICPU_LOGE("batch_size: %d != labels_t.size(): %d", batch_size, labels_t.size());
      return kAicpuKernelStateInternalError;
    }

    for (int64_t b = 0; b < batch_size; ++b) {
      if (seq_len_t(b) > max_time) {
        AICPU_LOGE("seq_len_t(%d): %d > max_time:%d", b, seq_len_t(b), max_time);
        return kAicpuKernelStateInternalError;
      }
    }

    auto loss_t = loss.vec<T>();

    auto gradient_t = gradient.tensor<T, 3>();
    auto inputs_t = inputs.tensor<T, 3>();
    std::vector<OutputMap> gradient_list_t;
    std::vector<InputMap> input_list_t;

    for (int64_t t = 0; t < max_time; ++t) {
      input_list_t.emplace_back(inputs_t.data() + t * batch_size * num_classes, batch_size, num_classes);
      gradient_list_t.emplace_back(gradient_t.data() + t * batch_size * num_classes, batch_size, num_classes);
    }

    gradient_t.setZero();

    // Assumption: the blank index is num_classes - 1
    ctc::CTCLossCalculator<T> ctc_loss_calculator(num_classes - 1, 0);
    ctc_loss_calculator.CalculateLoss(seq_len_t, labels_t, input_list_t, preprocess_collapse_repeated_,
                                      ctc_merge_repeated_, ignore_longer_outputs_than_inputs_, &loss_t,
                                      &gradient_list_t);

    return kAicpuKernelStateSucess;
  }
};
}  // namespace aicpu

#endif  // _AICPU_OPS_CTC_LOSS_KERNELS_H
