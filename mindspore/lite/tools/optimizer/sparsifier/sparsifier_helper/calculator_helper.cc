/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include <include/errorcode.h>
#include <anf.h>
#include <anf_utils.h>
#include "calculator_helper.h"
namespace mindspore {
namespace opt {
MemoryHelper &CalculatorHelper::memory_helper_ = MemoryHelper::get_instance();

void CalculatorHelper::CalculateSparsify() {
  int cur_iter = 0;
  int total_iter = 500;
  float target_sparsity = 0.7;
  float init_sparsity = 0.1;
  Vector<float> weight_pool;
  std::unordered_map<std::string, float> l2value_map;

  // weight pooling
  for (auto & student_sparsify_node : memory_helper_.student_sparsify_nodes_) {
    auto weight_param = student_sparsify_node.second.weights->cast<ParameterPtr>()->default_param();
    auto weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(weight_param);
    auto weight_data = reinterpret_cast<float *>(weight_tensor->data_c());
    float value = 0.0;
    for (int i = 0; i < weight_tensor->DataSize(); ++i) {
      value += weight_data[i] * weight_data[i];
    }
    float l2_value = std::sqrt(value);
    l2value_map[student_sparsify_node.first] = l2_value;
    for (int i = 0; i < weight_tensor->DataSize(); ++i) {
      weight_pool.push_back(std::abs(weight_data[i]) / l2_value);
    }
  }

  std::sort(weight_pool.begin(), weight_pool.end());
  float cur_sparsity = target_sparsity + (init_sparsity - target_sparsity) * std::pow((1 - cur_iter / total_iter),3);
  float weight_threshold = Quantile(weight_pool, cur_sparsity);

  Vector<float> stu_data_chunk;
  Vector<float> tea_data_chunk;
  for (auto & stu_node : memory_helper_.student_sparsify_nodes_) {
    auto tea_node = memory_helper_.teacher_sparsify_nodes_[stu_node.first];
    auto tea_weight_param = tea_node.weights->cast<ParameterPtr>()->default_param();
    auto tea_weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(tea_weight_param);
    auto tea_weight_data = reinterpret_cast<float *>(tea_weight_tensor->data_c());

    auto stu_weight_param = stu_node.second.weights->cast<ParameterPtr>()->default_param();
    auto stu_weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(stu_weight_param);
    auto stu_weight_data = reinterpret_cast<float *>(stu_weight_tensor->data_c());
    for (int i = 0; i < stu_weight_tensor->DataSize(); i++) {
      stu_weight_data[i] = std::abs(stu_weight_data[i]) / l2value_map[stu_node.first] > weight_threshold ? stu_weight_data[i] : 0.0;
    }

    ShapeVector shape = stu_node.second.weights->abstract()->GetShapeTrack()->cast<abstract::ShapePtr>()->shape();
    auto channel_num = shape.at(0);
    auto data_chunk_size = shape.back();
    for (int i = 0; i < channel_num; i++) {
      stu_data_chunk.push_back(stu_weight_data[i]);
      tea_data_chunk.push_back(tea_weight_data[i]);
      if (stu_data_chunk.size() == (size_t) data_chunk_size) {
        auto stu_mean = Mean(stu_data_chunk);
        auto stu_stddev = Stddev(stu_data_chunk, stu_mean);
        if (cur_iter == 0) {
          auto tea_mean = Mean(tea_data_chunk);
          auto tea_stddev = Stddev(tea_data_chunk, tea_mean);
          memory_helper_.teacher_node_stats[stu_node.first].mean = tea_mean;
          memory_helper_.teacher_node_stats[stu_node.first].stddev = tea_stddev;
        }
        auto lambda = memory_helper_.teacher_node_stats[stu_node.first].stddev / (stu_stddev + 1e-9);
        for (size_t j = 0; j < stu_data_chunk.size(); j++) {
          stu_weight_data[j + i - stu_data_chunk.size()] = lambda * stu_weight_data[j+i-stu_data_chunk.size()] +
                                                           memory_helper_.teacher_node_stats[stu_node.first].mean - lambda * stu_mean;
        }
        stu_data_chunk.clear();
        tea_data_chunk.clear();
      }
    }

  }
  
}

void CalculatorHelper::WeightUpdate() {
  // calculate student layer weight gradients and update weights
  /** the partial derivative of loss w.r.t weight equals layer input
  * convolves the partial derivative of loss w.r.t output of this layer
  * which is like \sigma{L}/\sigma{W^l} = A^{l-1} * \sigma{L}/\sigma{Z^l}
  */
//  double weight_learning_rate = 1e-4;
//  int batch_size = 10;
  for (auto &stu_node : memory_helper_.student_sparsify_nodes_) {
    auto tea_node = memory_helper_.teacher_sparsify_nodes_[stu_node.first];
    auto n = stu_node.second.inter_output_shape[0];
    auto h = stu_node.second.inter_output_shape[1];
    auto w = stu_node.second.inter_output_shape[2];
    auto oc = stu_node.second.inter_output_shape[3];
    auto stu_out = stu_node.second.inter_output;
    auto tea_out = tea_node.inter_output;

    auto ic = stu_node.second.inter_input_shape[3];
    auto stu_in = stu_node.second.inter_input;
    Vector<float> weight_partial_vec;
    Vector<float> bias_partial_vec;
    float w_partial = 0.0;
    float b_partial = 0.0;
    int iter = 0;
    int w_size = h * w * n;
    int b_size = ic * w_size;
    for (int oc_ = 0; oc_ < oc; oc_++) {
      for (int ic_ = 0; ic_ < ic; ic_++) {
        for (int h_ = 0; h_ < h; h_++) {
          for (int w_ = 0; w_ < w; w_++) {
            for (int n_ = 0; n_ < n; n_++) {
              if (iter != 0 && iter % w_size == 0) {
                weight_partial_vec.push_back(w_partial / n);
                w_partial = 0.0;
              }
              if ( iter != 0 && iter % b_size == 0) {
                bias_partial_vec.push_back(b_partial / n);
                b_partial = 0.0;
              }
              w_partial += (stu_out[oc_ + h_ * w * oc + w_ * oc + n_ * h * w * oc] -
                           tea_out[oc_ + h_ * w * oc + w_ * oc + n_ * h * w * oc]) * stu_in[ic_ + h_*w*ic + w_*ic + n_*h*w*ic];
              b_partial += (stu_out[oc_ + h_ * w * oc + w_ * oc + n_ * h * w * oc] - tea_out[oc_ + h_ * w * oc + w_ * oc + n_ * h * w * oc]);
              iter++;
            }
          }
        }
      }
    }
    Adam(stu_node.first, weight_partial_vec, bias_partial_vec);
    MS_LOG(ERROR) << "weight partial is " << weight_partial_vec << std::endl;
  }
  MS_LOG(ERROR) << "update weight finished!" << std::endl;
}

void CalculatorHelper::Adam(const string &node_name, const Vector<float> &weight_partial, const Vector<float> &bias_partial) {
  int cur_iter = 10;
  auto weight_param = memory_helper_.teacher_sparsify_nodes_[node_name].weights->cast<ParameterPtr>()->default_param();
  auto weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(weight_param);
  auto weight_data = reinterpret_cast<float *>(weight_tensor->data_c());
  auto oc = weight_tensor->shape()[0];
  auto ic = weight_tensor->shape()[3];
  if (memory_helper_.student_adam_stats.find(node_name) == memory_helper_.student_adam_stats.end()) {
    Vector<float> mv_w(oc*ic);
    Vector<float> mv_b(oc);
    memory_helper_.student_adam_stats[node_name].mt_w = Vector<float> (oc * ic, 0);
    memory_helper_.student_adam_stats[node_name].mt_b = Vector<float> (oc, 0);
    memory_helper_.student_adam_stats[node_name].vt_w = Vector<float> (oc * ic, 0);
    memory_helper_.student_adam_stats[node_name].vt_b = Vector<float> (oc, 0);
  }
  for (int i = 0; i < oc*ic; i++) {
    float m_i = memory_helper_.student_adam_stats[node_name].mt_w[i];
    float v_i = memory_helper_.student_adam_stats[node_name].vt_w[i];
    m_i = m_i * memory_helper_.beta1 + (1 - memory_helper_.beta1) * weight_partial[i];
    double m_i_bias_corr = m_i / (1 - std::pow(memory_helper_.beta1, cur_iter));
    v_i = v_i * memory_helper_.beta2 + (1 - memory_helper_.beta2) * std::pow(weight_partial[i], 2);
    double v_i_bias_corr = v_i / (1 - std::pow(memory_helper_.beta2, cur_iter));
    weight_data[i] -= memory_helper_.learning_rate * m_i_bias_corr / (std::sqrt(v_i_bias_corr) + memory_helper_.eps);
  }
}

double CalculatorHelper::Mean(const Vector<float> &data) {
  double ans = 0.0;
  for (auto &item : data) {
    ans += item;
  }
  ans = ans / data.size();

  return ans;
}

double CalculatorHelper::Stddev(const Vector<float> &data, const double &mean) {
  double var = 0.0;
  for (auto &item : data) {
    var += std::pow(item - mean, 2);
  }

  return std::sqrt(var / data.size());
}

double CalculatorHelper::Quantile(const Vector<float> &data, const double &q) {
  const auto n = data.size();
  const auto id = (n - 1) * q;
  const auto lo = floor(id);
  const auto hi = ceil(id);
  const auto qs = data[lo];
  const auto h = id - lo;

  return (1.0 - h) * qs + h * data[hi];
}

}  // namespace opt
}  // namespace mindspore