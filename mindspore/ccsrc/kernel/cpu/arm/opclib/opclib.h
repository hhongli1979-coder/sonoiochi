/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_OPCLIB_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_OPCLIB_H

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "pack.h"
#include "op_attribute.h"
#include "kernel/cpu/arm/opclib/winograd_transform.h"
#include "kernel/cpu/arm/opclib/conv.h"
#include "kernel/cpu/arm/opclib/concat.h"
#include "kernel/cpu/arm/opclib/fullconnection.h"
#include "kernel/cpu/arm/opclib/pooling.h"
#include "kernel/cpu/arm/opclib/reshape.h"
#include "kernel/cpu/arm/opclib/softmax.h"
#include "kernel/cpu/arm/opclib/fused_batchnorm.h"




#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_OPCLIB_H
