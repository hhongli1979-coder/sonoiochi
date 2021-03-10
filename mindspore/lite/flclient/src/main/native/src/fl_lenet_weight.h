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

#include "nnacl/common_func.h"
#include "nnacl/conv_parameter.h"
#include "nnacl/fp32/activation.h"
#include "nnacl/fp32/arithmetic.h"
#include "nnacl/fp32/conv.h"
#include "nnacl/fp32/matmul.h"
#include "nnacl/fp32/softmax.h"
#include "nnacl/fp32_grad/activation_grad.h"
#include "nnacl/fp32_grad/gemm.h"
#include "nnacl/fp32_grad/optimizer.h"
#include "nnacl/fp32_grad/pack_ext.h"
#include "nnacl/fp32_grad/pooling_grad.h"
#include "nnacl/fp32_grad/softmax_grad.h"
#include "nnacl/minimal_filtering_generator.h"
#include "nnacl/pack.h"
#include "nnacl/pooling_parameter.h"
#include "nnacl/reshape.h"
#include "nnacl/softmax_parameter.h"
#include "runtime/kernel/fp32/add.h"
#include "runtime/kernel/fp32/max_pooling.h"
#include "runtime/kernel/fp32_grad/apply_momentum.h"
#include "runtime/kernel/fp32_grad/biasadd_grad.h"
#include "runtime/kernel/fp32_grad/compute_gradient.h"
#include "runtime/kernel/fp32_grad/conv_filter_grad.h"
#include "runtime/kernel/fp32_grad/conv_input_grad.h"
#include "runtime/kernel/fp32_grad/init_matrix.h"
#include "runtime/kernel/fp32_grad/sparse_softmax_cross_entropy_with_logist.h"
#include "train_parameters.h"
#include "microtensor.h"

extern unsigned char * fl_lenet_B;
extern  float fl_lenet_W0[];
extern  float fl_lenet_W1[];
extern  float fl_lenet_W10[];
extern  float fl_lenet_W11[];
extern  float fl_lenet_W12[];
extern  float fl_lenet_W13[];
extern  float fl_lenet_W15[];
extern  float fl_lenet_W17[];
extern  float fl_lenet_W18[];
extern  float fl_lenet_W19[];
extern  float fl_lenet_W2[];
extern  float fl_lenet_W21[];
extern  float fl_lenet_W24[];
extern  float fl_lenet_W26[];
extern  float fl_lenet_W28[];
extern  float fl_lenet_W3[];
extern  float fl_lenet_W32[];
extern  float fl_lenet_W35[];
extern  float fl_lenet_W37[];
extern  float fl_lenet_W39[];
extern  float fl_lenet_W4[];
extern  float fl_lenet_W43[];
extern  float fl_lenet_W46[];
extern  float fl_lenet_W48[];
extern  float fl_lenet_W5[];
extern  float fl_lenet_W51[];
extern  float fl_lenet_W52[];
extern  float fl_lenet_W6[];
extern  float fl_lenet_W7[];
extern  float fl_lenet_W8[];
extern  float fl_lenet_W9[];
