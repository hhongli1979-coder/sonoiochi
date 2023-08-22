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
* limitations under the cense.
*/

#ifndef MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETERS_HEADER_H_
#define MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETERS_HEADER_H_

#include "nnacl/activation_parameter.h"
#include "nnacl/all_gather_parameter.h"
#include "nnacl/arg_min_max_parameter.h"
#include "nnacl/arithmetic_parameter.h"
#include "nnacl/arithmetic_self_parameter.h"
#include "nnacl/attention_parameter.h"
#include "nnacl/batch_to_space.h"
#include "nnacl/batchnorm_parameter.h"
#include "nnacl/broadcast_to_parameter.h"
#include "nnacl/call_parameter.h"
#include "nnacl/clip_parameter.h"
#include "nnacl/concat_parameter.h"
#include "nnacl/constant_of_shape_parameter.h"
#include "nnacl/conv_parameter.h"
#include "nnacl/crop_parameter.h"
#include "nnacl/cumsum_parameter.h"
#include "nnacl/custom_gru_parameter.h"
#include "nnacl/depth_to_space_parameter.h"
#include "nnacl/detection_post_process_parameter.h"
#include "nnacl/dynamic_quant_parameter.h"
#include "nnacl/exp_parameter.h"
#include "nnacl/fill_parameter.h"
#include "nnacl/flatten_parameter.h"
#include "nnacl/gather_parameter.h"
#include "nnacl/gelu_parameter.h"
#include "nnacl/glu_parameter.h"
#include "nnacl/group_norm_parameter.h"
#include "nnacl/gru_parameter.h"
#include "nnacl/instance_norm_parameter.h"
#include "nnacl/l2_norm_parameter.h"
#include "nnacl/layer_norm_parameter.h"
#include "nnacl/local_response_norm_parameter.h"
#include "nnacl/lsh_projection_parameter.h"
#include "nnacl/lstm_parameter.h"
#include "nnacl/matmul_parameter.h"
#include "nnacl/mul_parameter.h"
#include "nnacl/nllloss_parameter.h"
#include "nnacl/non_max_suppression_parameter.h"
#include "nnacl/one_hot_parameter.h"
#include "nnacl/pad_parameter.h"
#include "nnacl/partial_fusion_parameter.h"
#include "nnacl/pooling_parameter.h"
#include "nnacl/power_parameter.h"
#include "nnacl/predict_parameter.h"
#include "nnacl/prelu_parameter.h"
#include "nnacl/prior_box_parameter.h"
#include "nnacl/random_parameter.h"
#include "nnacl/range_parameter.h"
#include "nnacl/reduce_parameter.h"
#include "nnacl/reduce_scatter_parameter.h"
#include "nnacl/reshape_parameter.h"
#include "nnacl/resize_parameter.h"
#include "nnacl/reverse_sequence_parameter.h"
#include "nnacl/scale_parameter.h"
#include "nnacl/scatter_elements_parameter.h"
#include "nnacl/scatter_nd_parameter.h"
#include "nnacl/sequence_unstack_parameter.h"
#include "nnacl/skip_gram_parameter.h"
#include "nnacl/slice_parameter.h"
#include "nnacl/softmax_parameter.h"
#include "nnacl/space_to_depth_parameter.h"
#include "nnacl/sparse_to_dense_parameter.h"
#include "nnacl/splice_parameter.h"
#include "nnacl/split_parameter.h"
#include "nnacl/squeeze_parameter.h"
#include "nnacl/stack_parameter.h"
#include "nnacl/strided_slice_parameter.h"
#include "nnacl/tensor_array_parameter.h"
#include "nnacl/tensorlist_parameter.h"
#include "nnacl/tile_parameter.h"
#include "nnacl/transpose_parameter.h"
#include "nnacl/triu_tril_parameter.h"
#include "nnacl/unsqueeze_parameter.h"
#include "nnacl/unstack_parameter.h"
#include "nnacl/upsample_parameter.h"
#include "nnacl/where_parameter.h"
#include "nnacl/int8/quant_dtype_cast_int8.h"
#include "nnacl/fp32/embedding_lookup_fp32.h"
#include "nnacl/fp32/gatherNd_fp32.h"
#include "nnacl/fp32/reverse_fp32.h"
#include "nnacl/fp32/roi_pooling_fp32.h"
#include "nnacl/fp32/space_to_batch_fp32.h"
#include "nnacl/fp32/topk_fp32.h"
#include "nnacl/fp32/unique_fp32.h"

#endif  // MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETERS_HEADER_H_
