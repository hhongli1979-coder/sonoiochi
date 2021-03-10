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
#include "fl_lenet_weight.h"
#include "fl_lenet.h"

// Get MemBuffer Size .
unsigned int fl_lenet_GetBufferSize() {
	 return 2225296 ;
}

// set Membuffer address.
void fl_lenet_SetBuffer( void *buffer) {
	 fl_lenet_B= buffer;
}

static const unsigned char *fl_lenet_I0 = 0;

static const unsigned char *fl_lenet_I1 = 0;

// Set input tensors.
int fl_lenet_SetInputs(const void **inputs, int num) {
	if (num !=2) { return -1;}
	fl_lenet_I0 = inputs[0];
	fl_lenet_I1 = inputs[1];
	return 0;
}

 // Get output tensors .
const MicroTensorList* fl_lenet_GetOutputs() {
  static MicroTensor fl_lenet_O[1] ;
  fl_lenet_O[0].ndim = 2;
  static int dim_0[] = {32, 62, };
  fl_lenet_O[0].dim = dim_0;
  fl_lenet_O[0].type = DataType_DT_FLOAT;
  fl_lenet_O[0].format = 0;
  fl_lenet_O[0].data =(fl_lenet_B + 161280);
  static MicroTensorList  fl_lenet_TensorArray;
  fl_lenet_TensorArray.num = 1;
  fl_lenet_TensorArray.tensor = &fl_lenet_O[0];
  return  &fl_lenet_TensorArray;
}

static FeatureParam feature_params[18] = {
	{"fc3.weight", fl_lenet_W10, 5208, DataType_DT_FLOAT},
	{"fc3.bias", fl_lenet_W12, 62, DataType_DT_FLOAT},
	{"moments.fc3.weight", fl_lenet_W17, 5208, DataType_DT_FLOAT},
	{"learning_rate", fl_lenet_W18, 1, DataType_DT_FLOAT},
	{"momentum", fl_lenet_W19, 1, DataType_DT_FLOAT},
	{"moments.fc3.bias", fl_lenet_W21, 62, DataType_DT_FLOAT},
	{"moments.fc2.weight", fl_lenet_W28, 10080, DataType_DT_FLOAT},
	{"moments.fc2.bias", fl_lenet_W32, 84, DataType_DT_FLOAT},
	{"moments.fc1.weight", fl_lenet_W39, 48000, DataType_DT_FLOAT},
	{"fc1.weight", fl_lenet_W4, 48000, DataType_DT_FLOAT},
	{"moments.fc1.bias", fl_lenet_W43, 120, DataType_DT_FLOAT},
	{"conv2.weight", fl_lenet_W46, 2400, DataType_DT_FLOAT},
	{"moments.conv2.weight", fl_lenet_W48, 2400, DataType_DT_FLOAT},
	{"conv1.weight", fl_lenet_W51, 450, DataType_DT_FLOAT},
	{"moments.conv1.weight", fl_lenet_W52, 450, DataType_DT_FLOAT},
	{"fc1.bias", fl_lenet_W6, 120, DataType_DT_FLOAT},
	{"fc2.weight", fl_lenet_W7, 10080, DataType_DT_FLOAT},
	{"fc2.bias", fl_lenet_W9, 84, DataType_DT_FLOAT},
};

int fl_lenet_UpdateFeatures(FeatureParam *features, int size) {
  for (int i = 0; i < size; ++i) {
    FeatureParam *src = features + i;
    FeatureParam dst;
    // find the dst feature
    bool is_find = false;
    for (int j = 0; j < 18; ++j) {
      if (strcmp(src->name, feature_params[j].name) == 0) {
        dst = feature_params[j];
        is_find = true;
        break;
      }
    }
    if (is_find == false) {
      MICRO_ERROR("invalid feature param: %s", src->name);
      return MICRO_ERROR;
    }
    if (src->elenums != dst.elenums) {
      MICRO_ERROR("feature %s elenums is mismatch, src: %lu, dst: %lu", src->name, src->elenums, dst.elenums);
      return MICRO_ERROR;
    }
    memcpy(dst.data, src->data, src->elenums * sizeof(float));
  }
  MICRO_INFO("update features map success");
  return MICRO_OK;
}

unsigned int fl_lenet_GetFeatureBufferSize() {
	return 531240;
}

FeatureParam *fl_lenet_GetFeatures(int *size) {
	*size = 18;
	return feature_params;
}


static int TruePredict = 0;

// net predict function
void fl_lenet_Predict() {
  {
		memset((fl_lenet_B + 602112), 0, 9216);
		memset((fl_lenet_B + 611328), 0, 24576);
    memset((fl_lenet_B + 635904), 0, 1024);
    memset((fl_lenet_B + 636928), 0, 144);
    float *tmp_buffer_address_list[4] = {(float *)(fl_lenet_B + 602112), (float *)(fl_lenet_B + 611328),
                                         (float *)(fl_lenet_B + 635904), (float *)(fl_lenet_B + 636928)};
    static struct ConvParameter conv_param_ = {{"", 4, 1}, {NULL}, 5,  5,  1, 1,  1,  1,  0, 0, 0, 0, 1,
                                               0,          32,     32, 32, 3, 32, 28, 28, 6, 1, 8, 4, ActType_No};
    float matrix_g[64];
    float matrix_gt[64];
    float matrix_a[64];
    float matrix_at[64];
    float matrix_b[64];
    float matrix_bt[64];
    float coef = 1.0f;
    if (8 == 8) {
      coef = 0.5f;
    }
    CookToomFilter(matrix_a, matrix_at, matrix_b, matrix_bt, matrix_g, matrix_gt, coef, 4, 5);
    WinogradWeightTransform(fl_lenet_W51, fl_lenet_W0, matrix_g, matrix_gt, 8, 8, 5, 3, 6, true);
    ConvWinogardFp32((float *)(fl_lenet_I0), (float *)(fl_lenet_W0), (float *)(fl_lenet_W1),
                     (float *)((fl_lenet_B + 0)), tmp_buffer_address_list, 0, &conv_param_, InputTransform8x8Unit,
                     OutputTransform8x4Unit);
  }
  {
		Fp32Relu((const float *)(fl_lenet_B + 0) + 0, 150528, (float *)(fl_lenet_B + 637072) + 0);
  }
  {
		static struct PoolingParameter pooling_parameter = {{"", 8, 1}, (PoolMode)(1), (RoundMode)(2), (ActType)(0), NULL, 2, 2, 28, 28, 32, 6, 14, 14, 32, 6, 0, 0, 0, 0, 2, 2, 1, 0, 0 };
		MaxPooling((float *)((fl_lenet_B + 637072)), (float *)((fl_lenet_B + 0)), &pooling_parameter, 0, -3.40282e+38, 3.40282e+38);
  }
  {
    memset((fl_lenet_B + 355328), 0, 10368);
    memset((fl_lenet_B + 365696), 0, 27648);
    memset((fl_lenet_B + 393344), 0, 576);
    memset((fl_lenet_B + 393920), 0, 288);
    float *tmp_buffer_address_list[4] = {(float *)(fl_lenet_B + 355328), (float *)(fl_lenet_B + 365696),
                                         (float *)(fl_lenet_B + 393344), (float *)(fl_lenet_B + 393920)};
    static struct ConvParameter conv_param_ = {{"", 4, 1}, {NULL}, 5,  5,  1, 1,  1,  1,  0,  0, 0, 0, 1,
                                               0,          32,     14, 14, 6, 32, 10, 10, 16, 1, 6, 2, ActType_No};
    float matrix_g[64];
    float matrix_gt[64];
    float matrix_a[64];
    float matrix_at[64];
    float matrix_b[64];
    float matrix_bt[64];
    float coef = 1.0f;
    if (6 == 8) {
      coef = 0.5f;
    }
    CookToomFilter(matrix_a, matrix_at, matrix_b, matrix_bt, matrix_g, matrix_gt, coef, 2, 5);
    WinogradWeightTransform(fl_lenet_W46, fl_lenet_W2, matrix_g, matrix_gt, 8, 6, 5, 6, 16, true);
    ConvWinogardFp32((float *)((fl_lenet_B + 0)), (float *)(fl_lenet_W2), (float *)(fl_lenet_W3), (float *)((fl_lenet_B + 150528)), tmp_buffer_address_list, 0, &conv_param_, InputTransform6x6Unit, OutputTransform6x2Unit);
  }
  {
		Fp32Relu((const float *)(fl_lenet_B + 150528) + 0, 51200, (float *)(fl_lenet_B + 355328) + 0);
  }
  {
		static struct PoolingParameter pooling_parameter = {{"", 8, 1}, (PoolMode)(1), (RoundMode)(2), (ActType)(0), NULL, 2, 2, 10, 10, 32, 16, 5, 5, 32, 16, 0, 0, 0, 0, 2, 2, 1, 0, 0 };
		MaxPooling((float *)((fl_lenet_B + 355328)), (float *)((fl_lenet_B + 560128)), &pooling_parameter, 0, -3.40282e+38, 3.40282e+38);
  }
  {
		PackNHWCToNCHWFp32((fl_lenet_B + 560128), (fl_lenet_B + 150528), 32, 25, 16);
  }
  {
		Reshape((float *)((fl_lenet_B + 150528)), (float *)((fl_lenet_B + 201728)), 51200);
  }
  {
		MatMulParameter params_ = {{' ', }, 32, 120, 32, 0, 36, 0, 0, 0, 120, 400, 0, 0, 0, 1, 0, 1, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 201728), (float *)(fl_lenet_B + 252928), &params_);
		InitMatrixB((float *)fl_lenet_W4, (float *)(fl_lenet_B + 1239184), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 252928) + i * 14400;
			void *b_ptr_ = (fl_lenet_B + 1239184) + i * 48000;
			void *c_ptr_ = (fl_lenet_B + 611328) + i * 3840;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W5, ActType_No, 400, 32, 120, 120, OutType_Nhwc);
		}
  }
  {
		ArithmeticParameter bias_param = {{' ', }, 0, 2, 0, {32, 120, }, 0, {1, 120, }, 0, {32, 120, }, 0};
		BroadcastAdd((float *)(fl_lenet_B + 611328), (float *)fl_lenet_W6, (float *)(fl_lenet_B + 165888), (float *)(fl_lenet_B + 181248), (float *)(fl_lenet_B + 150528), 3840, &bias_param);
  }
  {
		Fp32Relu((const float *)(fl_lenet_B + 150528) + 0, 3840, (float *)(fl_lenet_B + 611328) + 0);
  }
  {
		MatMulParameter params_ = {{' ', }, 32, 84, 32, 0, 36, 0, 0, 0, 88, 120, 0, 0, 0, 1, 0, 1, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 611328), (float *)(fl_lenet_B + 161280), &params_);
		InitMatrixB((float *)fl_lenet_W7, (float *)(fl_lenet_B + 252928), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 161280) + i * 4320;
			void *b_ptr_ = (fl_lenet_B + 252928) + i * 10560;
			void *c_ptr_ = (fl_lenet_B + 150528) + i * 2688;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W8, ActType_No, 120, 32, 84, 84, OutType_Nhwc);
		}
  }
  {
		ArithmeticParameter bias_param = {{' ', }, 0, 2, 0, {32, 84, }, 0, {1, 84, }, 0, {32, 84, }, 0};
		BroadcastAdd((float *)(fl_lenet_B + 150528), (float *)fl_lenet_W9, (float *)(fl_lenet_B + 172032), (float *)(fl_lenet_B + 182784), (float *)(fl_lenet_B + 161280), 2688, &bias_param);
  }
  {
		Fp32Relu((const float *)(fl_lenet_B + 161280) + 0, 2688, (float *)(fl_lenet_B + 150528) + 0);
  }
  {
		MatMulParameter params_ = {{' ', }, 32, 62, 32, 0, 36, 0, 0, 0, 64, 84, 0, 0, 0, 1, 0, 1, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 161280), &params_);
		InitMatrixB((float *)fl_lenet_W10, (float *)(fl_lenet_B + 173376), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 161280) + i * 3024;
			void *b_ptr_ = (fl_lenet_B + 173376) + i * 5376;
			void *c_ptr_ = (fl_lenet_B + 626688) + i * 1984;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W11, ActType_No, 84, 32, 62, 62, OutType_Nhwc);
		}
  }
  {
		ArithmeticParameter bias_param = {{' ', }, 0, 2, 0, {32, 62, }, 0, {1, 62, }, 0, {32, 62, }, 0};
		BroadcastAdd((float *)(fl_lenet_B + 626688), (float *)fl_lenet_W12, (float *)(fl_lenet_B + 169216), (float *)(fl_lenet_B + 177152), (float *)(fl_lenet_B + 161280), 1984, &bias_param);
  }
  float *output = (float *)(fl_lenet_B + 161280);
  int *label = (int *)(fl_lenet_I1);
  for (int j = 0; j < 32; ++j) {
    float max = output[j * 62];
    int index = 0;
    for (int k = 0; k < 62; ++k) {
      float curr = output[j * 62 + k];
      if (curr > max) {
        max = curr;
        index = k;
      }
      // printf("%d|%f, ",j * 62 + k, curr);
      // printf("%f, ", curr);
    }
    if (index == label[j]) {
      TruePredict++;
    }
    // printf("\n");
    // printf("%d, ", index);
    // printf("===>>i: %d,\tclass: %d,\tlabel: %d\n", j, index, label[j]);
  }
}
typedef struct {
  float learning_rate;
  float base_lr;
  float gamma;
} LearningRateParams;

static LearningRateParams LrParams = {0.005, 0.005, 0.5};

static void fl_lenet_SetLearningRate(const int step, const int power) {
  LrParams.learning_rate = 0.01;
}

/**
 * compute loss and do step
 * @return loss
 */
float fl_lenet_ComputeLossAndStep() {
  float loss = 0;
  {
		memset((fl_lenet_B + 626696), 0, 1984*4);
		memset((fl_lenet_B + 169216), 0, 7936);
		static struct SoftmaxParameter softmax_param = {{"", 182, 1}, 1, {32, 62, 0, 0, 0, }, 1984, 2};
		static struct SoftmaxCrossEntropyParameter param = {{"", 182, 1}, 2, {32, 62, 0, 0, 0, }, 32, 62, 0};
		Softmax((float *)(fl_lenet_B + 161280), (float *)(fl_lenet_B + 626696), (float *)(fl_lenet_B + 169216), &softmax_param);
		SparseSoftmaxCrossEntropyWithLogitsForwardCompute((const int *)fl_lenet_I1, (const float *)(fl_lenet_B + 626696), (float *)(fl_lenet_B + 626688), &param);
    loss = ((float *)(fl_lenet_B + 626688))[0];
  }
  {
		memset((fl_lenet_B + 169216), 0, 1984*4);
		memset((fl_lenet_B + 177280), 0, 7936);
		static struct SoftmaxParameter softmax_param = {{"", 182, 1}, 1, {32, 62, 0, 0, 0, }, 1984, 2};
		static struct SoftmaxCrossEntropyParameter param = {{"", 182, 1}, 2, {32, 62, 0, 0, 0, }, 32, 62, 1};
		Softmax((float *)(fl_lenet_B + 161280), (float *)(fl_lenet_B + 169216), (float *)(fl_lenet_B + 177280), &softmax_param);
		SparseSoftmaxCrossEntropyWithLogitsGradCompute((const int *)fl_lenet_I1, (const float *)(fl_lenet_B + 169216), (float *)(fl_lenet_B + 626696), &param);
  }
  {
		MatMulParameter params_ = {{' ', }, 62, 84, 64, 0, 72, 0, 0, 0, 88, 32, 0, 0, 0, 1, 1, 0, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 626696), (float *)(fl_lenet_B + 182112), &params_);
		InitMatrixB((float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 252928), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 182112) + i * 2304;
			void *b_ptr_ = (fl_lenet_B + 252928) + i * 2816;
			void *c_ptr_ = (fl_lenet_B + 161280) + i * 5208;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W13, ActType_No, 32, 62, 84, 84, OutType_Nhwc);
		}
  }
  {
		MatMulParameter params_ = {{' ', }, 32, 84, 32, 0, 36, 0, 0, 0, 88, 62, 0, 0, 0, 1, 0, 0, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 626696), (float *)(fl_lenet_B + 252928), &params_);
		InitMatrixB((float *)fl_lenet_W10, (float *)(fl_lenet_B + 261856), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 252928) + i * 2232;
			void *b_ptr_ = (fl_lenet_B + 261856) + i * 5456;
			void *c_ptr_ = (fl_lenet_B + 182112) + i * 2688;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W15, ActType_No, 62, 32, 84, 84, OutType_Nhwc);
		}
  }
  {
		ArithmeticParameter param = {{' ', }, 0, 2, 0, {32, 62, }, 0, {0, 0, }, 0, {1, 62, }, 0, {}, {}, {}, {}, {}};
		BiasAddGrad((const float *)(fl_lenet_B + 626696), (float *)(fl_lenet_B + 634632), &param);
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W10, (float *)fl_lenet_W17, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 161280), ((float *)fl_lenet_W19)[0], 5208, &param);
  }
  {
		ReluGrad((float *)(fl_lenet_B + 182112), (float *)(fl_lenet_B + 150528), 2688, (float *)(fl_lenet_B + 161280));
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W12, (float *)fl_lenet_W21, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 634632), ((float *)fl_lenet_W19)[0], 62, &param);
  }
  {
		MatMulParameter params_ = {{' ', }, 84, 120, 84, 0, 84, 0, 0, 0, 120, 32, 0, 0, 0, 1, 1, 0, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 161280), (float *)(fl_lenet_B + 150528), &params_);
		InitMatrixB((float *)(fl_lenet_B + 611328), (float *)(fl_lenet_B + 172032), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 150528) + i * 2688;
			void *b_ptr_ = (fl_lenet_B + 172032) + i * 3840;
			void *c_ptr_ = (fl_lenet_B + 252928) + i * 10080;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W24, ActType_No, 32, 84, 120, 120, OutType_Nhwc);
		}
  }
  {
		MatMulParameter params_ = {{' ', }, 32, 120, 32, 0, 36, 0, 0, 0, 120, 84, 0, 0, 0, 1, 0, 0, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 161280), (float *)(fl_lenet_B + 187392), &params_);
		InitMatrixB((float *)fl_lenet_W7, (float *)(fl_lenet_B + 293248), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 187392) + i * 3024;
			void *b_ptr_ = (fl_lenet_B + 293248) + i * 10080;
			void *c_ptr_ = (fl_lenet_B + 172032) + i * 3840;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W26, ActType_No, 84, 32, 120, 120, OutType_Nhwc);
		}
  }
  {
		ArithmeticParameter param = {{' ', }, 0, 2, 0, {32, 84, }, 0, {0, 0, }, 0, {1, 84, }, 0, {}, {}, {}, {}, {}};
		BiasAddGrad((const float *)(fl_lenet_B + 161280), (float *)(fl_lenet_B + 634896), &param);
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W7, (float *)fl_lenet_W28, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 252928), ((float *)fl_lenet_W19)[0], 10080, &param);
  }
  {
		ReluGrad((float *)(fl_lenet_B + 172032), (float *)(fl_lenet_B + 611328), 3840, (float *)(fl_lenet_B + 150528));
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W9, (float *)fl_lenet_W32, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 634896), ((float *)fl_lenet_W19)[0], 84, &param);
  }
  {
		MatMulParameter params_ = {{' ', }, 120, 400, 120, 0, 120, 0, 0, 0, 400, 32, 0, 0, 0, 1, 1, 0, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 611328), &params_);
		InitMatrixB((float *)(fl_lenet_B + 201728), (float *)(fl_lenet_B + 252928), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 611328) + i * 3840;
			void *b_ptr_ = (fl_lenet_B + 252928) + i * 12800;
			void *c_ptr_ = (fl_lenet_B + 1239184) + i * 48000;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W35, ActType_No, 32, 120, 400, 400, OutType_Nhwc);
		}
  }
  {
		MatMulParameter params_ = {{' ', }, 32, 400, 32, 0, 36, 0, 0, 0, 400, 120, 0, 0, 0, 1, 0, 0, 0, 0, 0};
		InitMatrixA((float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 217088), &params_);
		InitMatrixB((float *)fl_lenet_W4, (float *)(fl_lenet_B + 1431184), &params_);
		for (int i = 0; i < 1; ++i) {
			void *a_ptr_ = (fl_lenet_B + 217088) + i * 4320;
			void *b_ptr_ = (fl_lenet_B + 1431184) + i * 48000;
			void *c_ptr_ = (fl_lenet_B + 165888) + i * 12800;
			MatMulOpt(a_ptr_, b_ptr_, c_ptr_, fl_lenet_W37, ActType_No, 120, 32, 400, 400, OutType_Nhwc);
		}
  }
  {
		ArithmeticParameter param = {{' ', }, 0, 2, 0, {32, 120, }, 0, {0, 0, }, 0, {1, 120, }, 0, {}, {}, {}, {}, {}};
		BiasAddGrad((const float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 635248), &param);
  }
  {
		Reshape((float *)((fl_lenet_B + 165888)), (float *)((fl_lenet_B + 217088)), 51200);
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W4, (float *)fl_lenet_W39, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 1239184), ((float *)fl_lenet_W19)[0], 48000, &param);
  }
  {
		PackNCHWToNHWCFp32((fl_lenet_B + 217088), (fl_lenet_B + 150528), 32, 25, 16);
  }
  {
		PoolingParameter pool_param = {{"", 131, 1}, (PoolMode)(1), (RoundMode)(2), (ActType)(0), NULL, 2, 2, 10, 10, 32, 16, 5, 5, 32, 16, 0, 0, 0, 0, 2, 2, 1, 0, 0};
		MaxPoolingGrad((const float *)(fl_lenet_B + 355328), (const float *)(fl_lenet_B + 560128), (const float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 1239184), &pool_param, 0);
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W6, (float *)fl_lenet_W43, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 635248), ((float *)fl_lenet_W19)[0], 120, &param);
  }
  {
		ReluGrad((float *)(fl_lenet_B + 1239184), (float *)(fl_lenet_B + 355328), 51200, (float *)(fl_lenet_B + 150528));
  }
  {
		static struct ConvParameter conv_param = {{"", 129, 1}, {NULL}, 5, 5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 32, 14, 14, 6, 32, 10, 10, 16, 1, 0, 0, 0};
		ConvFilterGrad((float *)(fl_lenet_B + 0), (float *)(fl_lenet_B + 150528), (float *)(fl_lenet_B + 355328), (float *)(fl_lenet_B + 364928), 1800, 37632, 12, &conv_param);
  }
  {
		static struct ConvParameter conv_param = {{"", 130, 1}, {NULL}, 5, 5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 32, 14, 14, 6, 32, 10, 10, 16, 1, 0, 0, 0};
		ConvInputGrad((float *)(fl_lenet_B + 150528), (float *)fl_lenet_W46, (float *)(fl_lenet_B + 364928), (float *)(fl_lenet_B + 515456), 1800, 2400, 12, &conv_param);
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W46, (float *)fl_lenet_W48, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 355328), ((float *)fl_lenet_W19)[0], 2400, &param);
  }
  {
		PoolingParameter pool_param = {{"", 131, 1}, (PoolMode)(1), (RoundMode)(2), (ActType)(0), NULL, 2, 2, 28, 28, 32, 6, 14, 14, 32, 6, 0, 0, 0, 0, 2, 2, 1, 0, 0};
		MaxPoolingGrad((const float *)(fl_lenet_B + 637072), (const float *)(fl_lenet_B + 0), (const float *)(fl_lenet_B + 364928), (float *)(fl_lenet_B + 1623184), &pool_param, 0);
  }
  {
		ReluGrad((float *)(fl_lenet_B + 1623184), (float *)(fl_lenet_B + 637072), 150528, (float *)(fl_lenet_B + 0));
  }
  {
		static struct ConvParameter conv_param = {{"", 129, 1}, {NULL}, 5, 5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 32, 32, 32, 3, 32, 28, 28, 6, 1, 0, 0, 0};
		ConvFilterGrad((float *)fl_lenet_I0, (float *)(fl_lenet_B + 0), (float *)(fl_lenet_B + 626696), (float *)(fl_lenet_B + 602112), 900, 98304, 12, &conv_param);
  }
  {
		ApplyMomentumParameter param = {{"", 134, 1}, 0, 1};
		ApplyMomentumRun((float *)fl_lenet_W51, (float *)fl_lenet_W52, ((float *)fl_lenet_W18)[0], (const float *)(fl_lenet_B + 626696), ((float *)fl_lenet_W19)[0], 450, &param);
  }
  return loss;
}

// net training function
int fl_lenet_Train(const int epoch, const int iterations, bool use_train_param, const struct TrainParameter *parameter, const struct EarlyStop *early_stop) {
	if (iterations <= 0 || epoch <= 0) {
		MICRO_ERROR("error iterations or epoch!, epoch:%d, iterations:%d", epoch, iterations);
		return MICRO_ERROR;
	}
  MICRO_INFO("train epoch: %d, batch_num: %d", epoch, iterations);
  const void *origin_input[] = {fl_lenet_I0, fl_lenet_I1};
	for (int i = 0; i < epoch; ++i) {
		const void *input_ptr[2];
		float loss;
		for (int j = 0; j < iterations; ++j) {
			input_ptr[0] = origin_input[0] + j * 393216;
			input_ptr[1] = origin_input[1] + j * 128;
			for (int k = 0; k < 2; ++k) {
				if (input_ptr[k] == NULL) {
					MICRO_ERROR("input[%d] data is NULL, epoch:%d, step:%d", k, i, j);
					return MICRO_ERROR;
				}
			}
			fl_lenet_SetLearningRate(1, i);
			fl_lenet_SetInputs(input_ptr, 2);
			fl_lenet_Predict();
			loss = fl_lenet_ComputeLossAndStep();
		}
    float accuracy = (float)(TruePredict)/(32*iterations);
    MICRO_INFO("Epoch: %d, Acc: %f, Loss: %f, Learning Rate: %f", i, accuracy, loss, LrParams.learning_rate);
    TruePredict = 0;
	}
	fl_lenet_I0 = origin_input[0];
	fl_lenet_I1 = origin_input[1];
	return MICRO_OK;
}
