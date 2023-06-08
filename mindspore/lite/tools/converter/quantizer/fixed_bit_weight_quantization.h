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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_FIXED_BIT_WEIGHT_QUANTIZATION_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_FIXED_BIT_WEIGHT_QUANTIZATION_H

#include <vector>
#include <functional>
#include <map>
#include <memory>
#include "ir/tensor.h"
#include "schema/inner/model_generated.h"
#include "src/common/log_adapter.h"
#include "src/common/quant_utils.h"
#include "tools/converter/quantizer/quant_params.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "mindspore/core/ir/quantization_param.h"

namespace mindspore::lite::quant {
class FixedBitWeightQuantization {
 public:
  FixedBitWeightQuantization() = default;

  ~FixedBitWeightQuantization() = default;

  int QuantFilter(const AnfNodePtr &parameter_node, const tensor::TensorPtr &weight, const PrimitivePtr &primitive,
                  quant::QuantType quant_type, int quant_max, int quant_min, size_t bit_num,
                  WeightQuantType weight_quant_type, TypeId quant_data_type, int index, int preferred_dim,
                  bool symmetric = false, bool narrow_range = false, bool bias_correction = true);

  int StatisticsFilter(const tensor::TensorPtr &weight, const PrimitivePtr &primitive, quant::QuantType quant_type,
                       int quant_max, int quant_min, size_t bit_num, WeightQuantType weight_quant_type,
                       TypeId quant_data_type, int index, int preferred_dim, bool symmetric = false,
                       bool narrow_range = false);

  int QuantBias(const ParameterPtr &weight, const ParameterPtr &bias,
                const std::vector<schema::QuantParamT> &active_quant_params);

  int QuantBias(const ParameterPtr &bias, const PrimitivePtr &primitive);

 private:
  int ComputeBiasDataAndQuantParam(const std::vector<double> &bias_scales, const std::vector<double> &input_scales,
                                   const float *raw_datas, std::vector<schema::QuantParamT> *weight_quant_params,
                                   const tensor::TensorPtr &weight, std::vector<schema::QuantParamT> *bias_quant_params,
                                   std::vector<int32_t> *quant_datas);

  int ComputeBiasDataAndQuantParam(const std::vector<double> &bias_scales, const std::vector<double> &input_scales,
                                   const float *raw_datas, const QuantParamHolderPtr &quant_param_holder,
                                   std::vector<schema::QuantParamT> *quant_params, std::vector<int32_t> *quant_datas);

  template <typename T>
  int FixedBitQuantFilter(const AnfNodePtr &parameter_node, const tensor::TensorPtr &weight,
                          const PrimitivePtr &primitive, quant::QuantType quant_type, int quant_max, int quant_min,
                          size_t bit_num, WeightQuantType weight_quant_type, TypeId quant_data_type, int index,
                          int preferred_dim, bool symmetric = false, bool narrow_range = false,
                          bool bias_correction = true) {
    size_t elem_count = weight->DataSize();
    auto *raw_data = static_cast<float *>(weight->data_c());
    if (raw_data == nullptr) {
      MS_LOG(ERROR) << "rawDatas is nullptr";
      return RET_ERROR;
    }
    std::vector<T> quant_data(elem_count);
    auto status =
      FixedBitStatisticsFilter<T>(weight, primitive, quant_type, quant_max, quant_min, bit_num, weight_quant_type,
                                  index, preferred_dim, &quant_data, symmetric, narrow_range, bias_correction);
    if (status == RET_NO_CHANGE) {
      return status;
    } else if (status != RET_OK) {
      MS_LOG(ERROR) << "FixedBitStatisticsFilter failed : " << status;
      return status;
    }
    status = UpdateTensorDataAndSize(parameter_node, weight, quant_data.data(), quant_data.size() * sizeof(T),
                                     quant_data_type);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "UpdateTensorDataAndSize error";
      return RET_ERROR;
    }
    auto quant_type_value = MakeValue(static_cast<int>(quant_type));
    MS_CHECK_TRUE_MSG(quant_type_value != nullptr, RET_ERROR, "quant_type is nullptr.");
    primitive->AddAttr(quant::kQuantType, quant_type_value);
    return RET_OK;
  }

  template <typename T>
  int FixedBitStatisticsFilter(const tensor::TensorPtr &weight, const PrimitivePtr &primitive,
                               quant::QuantType quant_type, int quant_max, int quant_min, size_t bit_num,
                               WeightQuantType weight_quant_type, int index, int preferred_dim,
                               std::vector<T> *quant_data, bool symmetric = false, bool narrow_range = false,
                               bool bias_correction = true) {
    MS_ASSERT(weight != nullptr);
    MS_ASSERT(primitive != nullptr);
    auto dims = weight->shape();
    if (weight_quant_type == FIXED_BIT_PER_CHANNEL) {
      if (dims.size() <= 1) {
        MS_LOG(WARNING) << "dims is " << dims.size() << " can not per_channel";
        weight_quant_type = FIXED_BIT_PER_LAYER;
      }
    }
    if (weight->data_type_c() != kNumberTypeFloat32) {
      MS_LOG(ERROR) << "data type is not Float32.";
      return RET_ERROR;
    }

    std::vector<schema::QuantParamT> quant_params;
    int ret = RET_OK;
    bool cal_gain = (quant_type == QUANT_WEIGHT) && bias_correction ? true : false;
    if (weight_quant_type == FIXED_BIT_PER_CHANNEL) {
      ret = DoPerChannelQuant<T>(static_cast<float *>(weight->data_c()), weight->DataSize(), &quant_params, quant_max,
                                 quant_min, bit_num, quant_data, ConvertShapeVectorToInt32(dims), preferred_dim,
                                 cal_gain, symmetric, narrow_range);
      if (ret == RET_NO_CHANGE) {
        return ret;
      } else if (ret != RET_OK) {
        MS_LOG(ERROR) << "Do per channel quant failed.";
        return ret;
      }
    } else if (weight_quant_type == FIXED_BIT_PER_LAYER) {
      ret = DoPerLayerQuant<T>(static_cast<float *>(weight->data_c()), weight->DataSize(), &quant_params, quant_max,
                               quant_min, bit_num, quant_data, symmetric, narrow_range, cal_gain);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Do per layer quant failed.";
        return ret;
      }
    } else {
      MS_LOG(ERROR) << "Unsupported weight quant type:" << weight_quant_type;
      return RET_ERROR;
    }
    auto quantization_ptr = quant::ConvertQuantParamTToQuantizationParam(quant_params);
    CHECK_NULL_RETURN(quantization_ptr);
    weight->set_quant_param(std::vector<std::shared_ptr<mindspore::QuantizationParam>>{quantization_ptr});
    return ret;
  }

  template <typename T>
  int DoPerChannelQuant(const float *raw_datas, size_t elem_count, std::vector<schema::QuantParamT> *quant_params,
                        const int &quant_max, const int &quant_min, const size_t &bit_num, std::vector<T> *quant_datas,
                        const std::vector<int> &dims, int preferred_dim, bool cal_gain = true, bool symmetric = false,
                        bool narrow_range = false) {
    CHECK_NULL_RETURN(quant_params);
    if (raw_datas == nullptr || quant_datas == nullptr) {
      MS_LOG(ERROR) << "raw_data or quant_data is nullptr.";
      return RET_ERROR;
    }
    int ret;
    auto count = std::accumulate(std::begin(dims), std::end(dims), 1, std::multiplies<>());
    if (static_cast<size_t>(count) != elem_count) {
      MS_LOG(ERROR) << " element != count";
      return RET_ERROR;
    }

    CHECK_LESS_RETURN(dims.size(), static_cast<size_t>(preferred_dim + 1));
    if (cal_gain) {
      ret = CalPerChannelGain(bit_num, dims, preferred_dim);
      if (ret == RET_NO_CHANGE) {
        return RET_NO_CHANGE;
      }
    }

    std::vector<float> dequant_datas(quant_datas->size());
    // the key is bucket_index
    std::map<int, MinMax> per_channel_min_max;
    GetAllChannelMinMax(raw_datas, elem_count, dims, preferred_dim, &per_channel_min_max);

    // Cal Quant param
    for (auto min_max_map : per_channel_min_max) {
      float min = min_max_map.second.min;
      float max = min_max_map.second.max;
      ret = CalQuantizationParams(quant_params, min, max, bit_num, quant_min, quant_max, symmetric, narrow_range);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Cal quantization params failed.";
        return ret;
      }
    }
    // Do quant
    for (size_t i = 0; i < elem_count; i++) {
      float raw_data = raw_datas[i];
      auto bucket_index = GetBucketIndex(dims, preferred_dim, i);
      MS_CHECK_GT(static_cast<int>(quant_params->size()), bucket_index, RET_ERROR);
      auto quant_data = QuantizeData<T>(raw_data, &(quant_params->at(bucket_index)), quant_max, quant_min);
      (*quant_datas)[i] = quant_data;
      // cal dequant(use for cal weight bias)
      auto quant_param = quant_params->at(bucket_index);
      dequant_datas.at(i) = quant_param.scale * (quant_data - quant_param.zeroPoint);
    }

    if (cal_gain) {
      ret = CalWeightQuantBias(raw_datas, elem_count, dequant_datas, quant_params, dims, preferred_dim);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Cal weight quant bias failed.";
        return ret;
      }
    }
    return RET_OK;
  }

  int CalWeightQuantBias(const float *raw_datas, size_t elem_count, const std::vector<float> &dequant_datas,
                         std::vector<schema::QuantParamT> *quant_params, const std::vector<int> &dims,
                         int preferred_dim) {
    CHECK_NULL_RETURN(raw_datas);
    std::map<int, double> total_raws;
    std::map<int, double> total_dequants;
    std::map<int, double> average_raws;
    std::map<int, double> average_dequants;
    std::map<int, double> var_raws;
    std::map<int, double> var_dequants;
    size_t bucket_size = quant_params->size();
    int bucket_volume = static_cast<size_t>(elem_count / dims[preferred_dim]);
    // Init Map
    for (size_t i = 0; i < bucket_size; i++) {
      total_raws[i] = 0;
      total_dequants[i] = 0;
      average_raws[i] = 0;
      average_dequants[i] = 0;
      var_raws[i] = 0;
      var_dequants[i] = 0;
    }
    for (size_t data_index = 0; data_index < elem_count; data_index++) {
      auto data = raw_datas[data_index];
      auto dequant_data = dequant_datas[data_index];
      auto bucket_index = GetBucketIndex(dims, preferred_dim, data_index);
      total_raws[bucket_index] += data;
      total_dequants[bucket_index] += dequant_data;
    }
    for (size_t bucket_index = 0; bucket_index < bucket_size; bucket_index++) {
      average_raws[bucket_index] = total_raws[bucket_index] / bucket_volume;
      average_dequants[bucket_index] = total_dequants[bucket_index] / bucket_volume;
    }

    constexpr int pow_exponent = 2;
    for (size_t data_index = 0; data_index < elem_count; data_index++) {
      auto bucket_index = GetBucketIndex(dims, preferred_dim, data_index);
      var_raws[bucket_index] += std::pow(raw_datas[data_index] - average_raws[bucket_index], pow_exponent);
      var_dequants[bucket_index] += std::pow(dequant_datas[data_index] - average_dequants[bucket_index], pow_exponent);
    }
    for (size_t bucket_index = 0; bucket_index < bucket_size; bucket_index++) {
      var_raws[bucket_index] = std::sqrt(var_raws[bucket_index] / bucket_volume);
      var_dequants[bucket_index] = std::sqrt(var_dequants[bucket_index] / bucket_volume);
    }
    for (size_t bucket_index = 0; bucket_index < bucket_size; bucket_index++) {
      quant_params->at(bucket_index).varCorr = 1;
      if (fabs(var_raws[bucket_index]) > DBL_EPSILON && fabs(var_dequants[bucket_index]) > DBL_EPSILON) {
        auto temp_var_corr = var_raws[bucket_index] / var_dequants[bucket_index];
        const int min_var_corr = 0;
        const int max_var_corr = 10;
        if (temp_var_corr > min_var_corr && temp_var_corr < max_var_corr) {
          quant_params->at(bucket_index).varCorr = temp_var_corr;
        } else {
          MS_LOG(WARNING) << "unexpected var_corr: " << temp_var_corr;
        }
      }
      quant_params->at(bucket_index).meanCorr =
        average_raws[bucket_index] - average_dequants[bucket_index] * quant_params->at(bucket_index).varCorr;
      MS_LOG(INFO) << "dims:" << dims << " bucket_index:" << bucket_index
                   << " average_raws[bucket_index]:" << average_raws[bucket_index]
                   << " average_dequants[bucket_index]:" << average_dequants[bucket_index]
                   << " var_raws[bucket_index]:" << var_dequants[bucket_index]
                   << " var_dequants[bucket_index]:" << var_dequants[bucket_index]
                   << " varCorr:" << quant_params->at(bucket_index).varCorr
                   << " meanCorr:" << quant_params->at(bucket_index).meanCorr;
    }
    return RET_OK;
  }

  template <typename T>
  int DoPerLayerQuant(const float *raw_datas, size_t elem_count, std::vector<schema::QuantParamT> *quant_params,
                      const int &quant_max, const int &quant_min, const size_t &bit_num, std::vector<T> *quant_datas,
                      bool symmetric = false, bool narrow_range = false) {
    auto min_max = GetFloatMinMaxValue(raw_datas, elem_count);
    int status = CalQuantizationParams(quant_params, min_max.first, min_max.second, bit_num, quant_min, quant_max,
                                       symmetric, narrow_range);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "CalQuantizationParams failed" << status;
      return status;
    }
    // update data and datatype
    for (size_t i = 0; i < elem_count; i++) {
      float raw_data = raw_datas[i];
      MS_CHECK_TRUE_RET(!quant_params->empty(), RET_ERROR);
      auto quant_data = QuantizeData<T>(raw_data, &(quant_params->front()), quant_max, quant_min);
      (*quant_datas)[i] = quant_data;
    }
    return RET_OK;
  }

  template <typename T>
  T QuantizeData(float origin_data, const schema::QuantParamT *quant_param, int quant_max, int quant_min) {
    const auto scale = quant_param->scale;
    const int zero_point = quant_param->zeroPoint;
    if (scale <= SCALE_THREASHOLD) {
      return 0;
    }
    return [quant_max, quant_min, zero_point, scale, origin_data] {
      auto quant_data = std::round(origin_data / scale + zero_point);
      if (quant_data > quant_max) {
        quant_data = quant_max;
      } else if (quant_data < quant_min) {
        quant_data = quant_min;
      }
      return static_cast<T>(quant_data);
    }();
  }

  int CalQuantizationParams(std::vector<schema::QuantParamT> *quant_params, double real_min, double real_max,
                            int num_bits, int quant_min, int quant_max, bool symmetric, bool narrow_range) {
    float encode_min = real_min;
    float encode_max = real_max;
    EncodeMinMax(real_min, real_max, quant_min, quant_max, symmetric, &encode_min, &encode_max);
    auto q_range = quant_max - quant_min;
    double scale = (encode_max - encode_min) / q_range;
    if (fabs(scale) <= 0.0f) {
      MS_LOG(ERROR) << "divisor 'scale' cannot be 0";
      return RET_ERROR;
    }
    int zero_point = static_cast<int32_t>(std::round(quant_min - encode_min / scale));

    // The zero point should always be in the range of quantized value,
    // [qmin, qmax].
    MS_ASSERT(zero_point >= quant_min);
    MS_ASSERT(zero_point <= quant_max);

    schema::QuantParamT quant_param;
    quant_param.min = encode_min;
    quant_param.max = encode_max;
    quant_param.scale = scale;
    quant_param.zeroPoint = zero_point;
    quant_param.varCorr = 1.0;
    quant_param.meanCorr = 0;
    quant_param.numBits = num_bits;
    quant_param.narrowRange = narrow_range;

    quant_params->push_back(quant_param);
    return RET_OK;
  }
};
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_FIXED_BIT_WEIGHT_QUANTIZATION_H
