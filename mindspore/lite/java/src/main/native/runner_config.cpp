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

#include <jni.h>
#include "common/ms_log.h"
#include "include/api/model_parallel_runner.h"

extern "C" JNIEXPORT jlong JNICALL Java_com_mindspore_config_RunnerConfig_createRunnerConfig(JNIEnv *env,
                                                                                             jobject thiz) {
  auto runner_config = new (std::nothrow) mindspore::RunnerConfig();
  if (runner_config == nullptr) {
    MS_LOGE("new RunnerConfig fail!");
    return (jlong) nullptr;
  }
  return (jlong)runner_config;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_mindspore_config_RunnerConfig_createRunnerConfigWithContext(JNIEnv *env, jobject thiz, jlong context_ptr) {
  auto runner_config = new (std::nothrow) mindspore::RunnerConfig();
  if (runner_config == nullptr) {
    MS_LOGE("new RunnerConfig fail!");
    return (jlong) nullptr;
  }
  auto *c_context_ptr = reinterpret_cast<mindspore::Context *>(context_ptr);
  if (c_context_ptr == nullptr) {
    delete runner_config;
    MS_LOGE("Context pointer from java is nullptr");
    return (jlong) nullptr;
  }
  auto context = std::make_shared<mindspore::Context>();
  if (context == nullptr) {
    delete runner_config;
    MS_LOGE("Make context failed");
    return (jlong) nullptr;
  }
  context.reset(c_context_ptr);
  runner_config->SetContext(context);
  return (jlong)runner_config;
}

extern "C" JNIEXPORT void JNICALL Java_com_mindspore_config_RunnerConfig_setWorkersNum(JNIEnv *env, jobject thiz,
                                                                                       jstring runner_config_ptr,
                                                                                       jint workers_num) {
  auto *pointer = reinterpret_cast<mindspore::RunnerConfig *>(runner_config_ptr);
  if (pointer == nullptr) {
    MS_LOGE("runner config pointer from java is nullptr");
    return;
  }
  pointer->SetWorkersNum(workers_num);
}

extern "C" JNIEXPORT void JNICALL Java_com_mindspore_config_RunnerConfig_setConfigInfo(JNIEnv *env, jobject thiz,
                                                                                       jstring runner_config_ptr,
                                                                                       jstring section,
                                                                                       jobject hashMapConfig) {
  auto *pointer = reinterpret_cast<mindspore::RunnerConfig *>(runner_config_ptr);
  if (pointer == nullptr) {
    MS_LOGE("runner config pointer from java is nullptr");
    return;
  }
  const char *c_section = env->GetStringUTFChars(section, nullptr);
  std::string str_section(c_section, env->GetStringLength(section));

  jclass hashmapClass = env->FindClass("java/util/HashMap");
  jmethodID entrySetMID = env->GetMethodID(hashmapClass, "entrySet", "()Ljava/util/Set;");
  jobject setObj = env->CallObjectMethod(hashMapConfig, entrySetMID);
  jclass setClass = env->FindClass("java/util/Set");
  jmethodID iteratorMID = env->GetMethodID(setClass, "iterator", "()Ljava/util/Iterator;");
  jobject iteratorObj = env->CallObjectMethod(setObj, iteratorMID);
  jclass iteratorClass = env->FindClass("java/util/Iterator");
  jmethodID hasNextMID = env->GetMethodID(iteratorClass, "hasNext", "()Z");
  jmethodID nextMID = env->GetMethodID(iteratorClass, "next", "()Ljava/lang/Object;");

  jclass entryClass = env->FindClass("java/util/Map$Entry");
  jmethodID getKeyMID = env->GetMethodID(entryClass, "getKey", "()Ljava/lang/Object;");
  jmethodID getValueMID = env->GetMethodID(entryClass, "getValue", "()Ljava/lang/Object;");
  std::map<std::string, std::string> configInfo;
  while (env->CallBooleanMethod(iteratorObj, hasNextMID)) {
    jobject entryObj = env->CallObjectMethod(iteratorObj, nextMID);

    jstring keyJS = (jstring)env->CallObjectMethod(entryObj, getKeyMID);
    if (keyJS == nullptr) {
      continue;
    }
    const char *c_keyConfigInfo = env->GetStringUTFChars(keyJS, nullptr);
    std::string str_keyConfigInfo(c_keyConfigInfo, env->GetStringLength(keyJS));
    jstring valueObj = (jstring)env->CallObjectMethod(entryObj, getValueMID);
    if (valueObj == nullptr) {
      continue;
    }
    const char *c_valueConfigInfo = env->GetStringUTFChars(valueObj, nullptr);
    std::string str_valueConfigInfo(c_valueConfigInfo, env->GetStringLength(valueObj));
    configInfo.insert(std::make_pair(str_keyConfigInfo, str_valueConfigInfo));
    env->ReleaseStringUTFChars(keyJS, c_keyConfigInfo);
    env->ReleaseStringUTFChars(valueObj, c_valueConfigInfo);
    env->DeleteLocalRef(entryObj);
    env->DeleteLocalRef(keyJS);
    env->DeleteLocalRef(valueObj);
  }
  env->DeleteLocalRef(hashmapClass);
  env->DeleteLocalRef(setObj);
  env->DeleteLocalRef(setClass);
  env->DeleteLocalRef(iteratorObj);
  env->DeleteLocalRef(iteratorClass);
  env->DeleteLocalRef(entryClass);
  pointer->SetConfigInfo(str_section, configInfo);
  env->ReleaseStringUTFChars(section, c_section);
}

extern "C" JNIEXPORT void JNICALL Java_com_mindspore_config_RunnerConfig_free(JNIEnv *env, jobject thiz,
                                                                              jlong runner_config_ptr) {
  auto *pointer = reinterpret_cast<void *>(runner_config_ptr);
  if (pointer == nullptr) {
    MS_LOGE("Model pointer from java is nullptr");
    return;
  }
  auto *runner_config = static_cast<mindspore::RunnerConfig *>(pointer);
  delete (runner_config);
}
