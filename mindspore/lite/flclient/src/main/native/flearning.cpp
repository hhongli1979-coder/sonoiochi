#include "com_huawei_flclient_Train.h"
#include "train_parameters.h"
#include "fl_lenet.h"
#include "load_input.h"
#include "microtensor.h"
#include <vector>

static jobject fbb;
static jmethodID create_string_char;

jint CreateFeatureMap(JNIEnv *env, const char *name, float *data, size_t size) {
  jstring name1 = env->NewStringUTF(name);
  jint name_offset = env->CallIntMethod(fbb, create_string_char, name1);
  // 1. set data size
  jfloatArray ret = env->NewFloatArray(size);
  env->SetFloatArrayRegion(ret, 0, size, data);
  // 2. get methodid createDataVector
  jclass fm_cls = env->FindClass("mindspore/schema/FeatureMap");
  jmethodID createDataVector =
    env->GetStaticMethodID(fm_cls, "createDataVector", "(Lcom/google/flatbuffers/FlatBufferBuilder;[F)I");
  // 3. calc data offset
  jint data_offset = env->CallStaticIntMethod(fm_cls, createDataVector, fbb, ret);
  jmethodID createFeatureMap =
    env->GetStaticMethodID(fm_cls, "createFeatureMap", "(Lcom/google/flatbuffers/FlatBufferBuilder;II)I");
  jint fm_offset = env->CallStaticIntMethod(fm_cls, createFeatureMap, fbb, name_offset, data_offset);
  return fm_offset;
}

JNIEXPORT jint JNICALL Java_com_huawei_flclient_Train_setInput(JNIEnv *env, jobject thiz, jstring inputs,
                                                               jint batch_num) {
  // inputs buffer include the data and label
  // input tensor shape is [32, 32, 32, 3], byte_size = 393216
  void *inputs_binbuf[2];
  int inputs_size[2] = {batch_num * 393216, batch_num * 128};

  // get input binary file path
  char *rtn = nullptr;
  jclass clsstring = env->FindClass("java/lang/String");
  jstring strencode = env->NewStringUTF("GB2312");
  jmethodID mid = env->GetMethodID(clsstring, "getBytes", "(Ljava/lang/String;)[B");
  jbyteArray barr = (jbyteArray)env->CallObjectMethod(inputs, mid, strencode);
  jsize alen = env->GetArrayLength(barr);
  jbyte *ba = env->GetByteArrayElements(barr, JNI_FALSE);
  if (alen > 0) {
    rtn = new char[alen + 1];
    memcpy(rtn, ba, alen);
    rtn[alen] = 0;
  }
  env->ReleaseByteArrayElements(barr, ba, 0);
  int ret = ReadInputsFile(rtn, (void **)(inputs_binbuf), inputs_size, 2);
  if (ret != 0) {
    MICRO_ERROR("read inputs file failed\n");
    return -1;
  }
  ret = fl_lenet_SetInputs((const void **)(inputs_binbuf), 2);
  if (ret != 0) {
    MICRO_ERROR("set model inputs failed\n");
    return -1;
  }
  return 0;
}

static void *buffer;
JNIEXPORT jint JNICALL Java_com_huawei_flclient_Train_prepare(JNIEnv *env, jobject thiz) {
  unsigned int total_buffer_size = fl_lenet_GetBufferSize();
  buffer = malloc(total_buffer_size);
  if (buffer == nullptr) {
    MICRO_ERROR("malloc total_buffer failed!\n");
    return 1;
  }
  fl_lenet_SetBuffer(buffer);
  return 0;
}

JNIEXPORT jint JNICALL Java_com_huawei_flclient_Train_free(JNIEnv *env, jobject thiz) {
  if (!buffer) {
    free(buffer);
  }
  return 0;
}

JNIEXPORT jint JNICALL Java_com_huawei_flclient_Train_inference(JNIEnv *env, jobject thiz) {
  // temp code run Train function and calculate Accuracy
  // inputs files is test dateset file path
  int status = fl_lenet_Train(1, 1, false, nullptr, nullptr);
  if (status != 0) {
    MICRO_ERROR("do inference failed!\n");
    return MICRO_ERROR;
  }
  return MICRO_OK;
}

JNIEXPORT jint JNICALL Java_com_huawei_flclient_Train_train(JNIEnv *env, jobject thiz, jint epoch, jint batch_num) {
  // inputs files is train dateset file path
  int status = fl_lenet_Train(epoch, batch_num, false, nullptr, nullptr);
  if (status != 0) {
    MICRO_ERROR("do train failed!\n");
    return MICRO_ERROR;
  }
  return MICRO_OK;
}

JNIEXPORT jintArray JNICALL Java_com_huawei_flclient_Train_getFeaturesMap(JNIEnv *env, jobject thiz, jobject builder) {
  fbb = builder;
  jclass fb_clazz = env->GetObjectClass(builder);
  create_string_char = env->GetMethodID(fb_clazz, "createString", "(Ljava/lang/CharSequence;)I");
  int size = 0;
  FeatureParam *fps = fl_lenet_GetFeatures(&size);
  jintArray ret = env->NewIntArray(18);
  jint *data = env->GetIntArrayElements(ret, NULL);
  for (int i = 0; i < size; i++) {
    FeatureParam fp = fps[i];
    data[i] = CreateFeatureMap(env, fp.name, (float *)fp.data, fp.elenums);
    MICRO_DEBUG("upload feature: %s, elenums: %lu", fp.name, fp.elenums);
  }
  env->ReleaseIntArrayElements(ret, data, 0);
  return ret;
}

JNIEXPORT jint JNICALL Java_com_huawei_flclient_Train_updateFeatures(JNIEnv *env, jobject thiz, jobject features) {
  jclass arr_cls = env->GetObjectClass(features);
  jmethodID size_method = env->GetMethodID(arr_cls, "size", "()I");
  jmethodID get_method = env->GetMethodID(arr_cls, "get", "(I)Ljava/lang/Object;");

  jclass fm_cls = env->FindClass("mindspore/schema/FeatureMap");
  jmethodID weight_name_method = env->GetMethodID(fm_cls, "weightFullname", "()Ljava/lang/String;");
  jmethodID data_length_method = env->GetMethodID(fm_cls, "dataLength", "()I");
  jmethodID data_method = env->GetMethodID(fm_cls, "data", "(I)F");

  jclass clsstring = env->FindClass("java/lang/String");
  jmethodID mid = env->GetMethodID(clsstring, "getBytes", "(Ljava/lang/String;)[B");

  int size = env->CallIntMethod(features, size_method);
  // store FeatureMap to FeatureParm
  FeatureParam *features_param = (FeatureParam *)malloc(size * sizeof(FeatureParam));
  for (int i = 0; i < size; ++i) {
    FeatureParam *param = features_param + i;
    jobject feature = env->CallObjectMethod(features, get_method, i);
    // set feature_param name
    jstring weight_full_name = (jstring)env->CallObjectMethod(feature, weight_name_method);
    jstring strencode = env->NewStringUTF("GB2312");
    jbyteArray barr = (jbyteArray)env->CallObjectMethod(weight_full_name, mid, strencode);
    char *name = nullptr;
    jsize alen = env->GetArrayLength(barr);
    jbyte *ba = env->GetByteArrayElements(barr, JNI_FALSE);
    if (alen > 0) {
      name = new char[alen + 1];
      if (ba == nullptr) {
        MICRO_ERROR("name is nullptr");
        return MICRO_ERROR;
      }
      memcpy(name, ba, alen);
      name[alen] = 0;
    }
    param->name = name;
    env->ReleaseByteArrayElements(barr, ba, 0);
    int data_length = env->CallIntMethod(feature, data_length_method);
    float *data = static_cast<float *>(malloc(data_length * sizeof(float)));
    memset(data, 0, data_length * sizeof(float));
    for (int j = 0; j < data_length; ++j) {
      float *addr = data + j;
      *addr = env->CallFloatMethod(feature, data_method, j);
    }
    param->data = data;
    param->elenums = data_length;
    param->type = DataType_DT_FLOAT;
    MICRO_INFO("get feature: %s, elenums: %lu", param->name, param->elenums);
  }
  fl_lenet_UpdateFeatures(features_param, size);
  free(features_param);
  return MICRO_OK;
}
