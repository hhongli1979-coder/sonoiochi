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
#include "src/runtime/infer_manager.h"
#include "schema/model_generated.h"
#include "nnacl/infer/assign_infer.h"
#include "nnacl/infer/assign_add_infer.h"
#include "nnacl/infer/common_infer.h"
#include "nnacl/infer/adam_infer.h"
#include "nnacl/infer/add_sub_grad_infer.h"
#include "nnacl/infer/apply_momentum_infer.h"
#include "nnacl/infer/arithmetic_grad_infer.h"
#include "nnacl/infer/binary_cross_entropy_infer.h"
#include "nnacl/infer/bias_grad_infer.h"
#include "nnacl/infer/bn_grad_infer.h"
#include "nnacl/infer/conv2d_grad_filter_infer.h"
#include "nnacl/infer/conv2d_grad_input_infer.h"
#include "nnacl/infer/dropout_grad_infer.h"
#include "nnacl/infer/group_conv2d_grad_input_infer.h"
#include "nnacl/infer/maximum_grad_infer.h"
#include "nnacl/infer/pooling_grad_infer.h"
#include "nnacl/infer/softmax_cross_entropy_infer.h"
#include "nnacl/infer/sgd_infer.h"
#include "nnacl/infer/sparse_softmax_cross_entropy_infer.h"
#include "nnacl/infer/strided_slice_grad_infer.h"
#include "nnacl/infer/dropout_infer.h"
#include "nnacl/infer/unsorted_segment_sum_infer.h"

namespace mindspore {
namespace lite {
REG_INFER_SHAPE(assign, mindspore::schema::PrimitiveType_Assign, AssignInferShape)
REG_INFER_SHAPE(assign_add, mindspore::schema::PrimitiveType_AssignAdd, AssignAddInferShape)
REG_INFER_SHAPE(add_grad, mindspore::schema::PrimitiveType_AddGrad, AddSubGradInferShape)
REG_INFER_SHAPE(abs_grad, mindspore::schema::PrimitiveType_AbsGrad, CommonInferShape)
REG_INFER_SHAPE(activation_grad, mindspore::schema::PrimitiveType_ActivationGrad, CommonInferShape)
REG_INFER_SHAPE(adam, mindspore::schema::PrimitiveType_Adam, AdamInferShape)
REG_INFER_SHAPE(avg_pool_grad, mindspore::schema::PrimitiveType_AvgPoolGrad, PoolingGradInferShape)
REG_INFER_SHAPE(apply_momentum, mindspore::schema::PrimitiveType_ApplyMomentum, ApplyMomentumInferShape)
REG_INFER_SHAPE(batchnorm_grad, mindspore::schema::PrimitiveType_BatchNormGrad, BnGradInferShape)
REG_INFER_SHAPE(biasadd_grad, mindspore::schema::PrimitiveType_BiasAddGrad, BiasGradInferShape)
REG_INFER_SHAPE(binary_cross, mindspore::schema::PrimitiveType_BinaryCrossEntropy, BinaryCrossEntropyInferShape)
REG_INFER_SHAPE(binary_cross_entropy_grad, mindspore::schema::PrimitiveType_BinaryCrossEntropyGrad, CommonInferShape)
REG_INFER_SHAPE(conv2d_backprop, mindspore::schema::PrimitiveType_Conv2DBackpropFilterFusion,
                Conv2dGradFilterInferShape)
REG_INFER_SHAPE(conv2d_backprop_input, mindspore::schema::PrimitiveType_Conv2DBackpropInputFusion,
                Conv2dGradInputInferShape)
REG_INFER_SHAPE(div_grad, mindspore::schema::PrimitiveType_DivGrad, ArithmeticGradInferShape)
REG_INFER_SHAPE(dropout, mindspore::schema::PrimitiveType_Dropout, DropoutInferShape)
REG_INFER_SHAPE(dropout_grad, mindspore::schema::PrimitiveType_DropoutGrad, DropoutGradInferShape)
REG_INFER_SHAPE(log_grad, mindspore::schema::PrimitiveType_LogGrad, CommonInferShape)
REG_INFER_SHAPE(maximum_grad, mindspore::schema::PrimitiveType_MaximumGrad, MaximumGradInferShape)
REG_INFER_SHAPE(max_pool_grad, mindspore::schema::PrimitiveType_MaxPoolGrad, PoolingGradInferShape)
REG_INFER_SHAPE(minimum_grad, mindspore::schema::PrimitiveType_MinimumGrad, MaximumGradInferShape)
REG_INFER_SHAPE(mul_grad, mindspore::schema::PrimitiveType_MulGrad, ArithmeticGradInferShape)
REG_INFER_SHAPE(sgd, mindspore::schema::PrimitiveType_SGD, SgdInferShape)
REG_INFER_SHAPE(softmax_cross_entropy_with_logits, mindspore::schema::PrimitiveType_SoftmaxCrossEntropyWithLogits,
                SoftmaxCrossEntropyInferShape)
REG_INFER_SHAPE(sub_grad, mindspore::schema::PrimitiveType_SubGrad, AddSubGradInferShape)
REG_INFER_SHAPE(neg_grad, mindspore::schema::PrimitiveType_NegGrad, CommonInferShape)
REG_INFER_SHAPE(power_grad, mindspore::schema::PrimitiveType_PowerGrad, CommonInferShape)
REG_INFER_SHAPE(sparse_softmax_cross_entropy, mindspore::schema::PrimitiveType_SparseSoftmaxCrossEntropy,
                SparseSoftmaxCrossEntropyInferShape)
REG_INFER_SHAPE(smoothl1_loss, mindspore::schema::PrimitiveType_SmoothL1Loss, CommonInferShape)
REG_INFER_SHAPE(smoothl1_loss_grad, mindspore::schema::PrimitiveType_SmoothL1LossGrad, CommonInferShape)
REG_INFER_SHAPE(sigmoid_cross_entropy_with_logits, mindspore::schema::PrimitiveType_SigmoidCrossEntropyWithLogits,
                CommonInferShape)
REG_INFER_SHAPE(sigmoid_cross_entropy_with_logits_grad,
                mindspore::schema::PrimitiveType_SigmoidCrossEntropyWithLogitsGrad, CommonInferShape)
REG_INFER_SHAPE(strided_slice_grad, mindspore::schema::PrimitiveType_StridedSliceGrad, StridedSliceGradInferShape)
REG_INFER_SHAPE(unsorted_segment_sum, mindspore::schema::PrimitiveType_UnsortedSegmentSum, UnsortedSegmentSumInferShape)
}  // namespace lite
}  // namespace mindspore
