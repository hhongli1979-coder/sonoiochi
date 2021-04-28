/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.huawei.flclient;

import com.google.flatbuffers.FlatBufferBuilder;
import mindspore.schema.FeatureMap;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Map;

public  class NativeTrain {
    static {
        System.loadLibrary("mindspore-lite-jni");
    }

    static native int setInput(String fileSet);

    static native int setBertInputFromArr(String trainFile,String[] vocabArray);

    static native long createSessionFromBuffer(ByteBuffer modelBuffer,int numThread);

    static native long createSession(String modelPath,long msConfigPtr);

    static native float infer(long sessionPtr);

    static native int[]  getInferLabels(long sessionPtr);

    static native int getInferLabel(long sessionPtr,String inputStr,String vocabFile);

    static native int getInferLabelFromVocab(long sessionPtr,String inputStr,String[] vocabArray, int topK);

    static native int train(long sessionPtr,int batch_size,int epoches,int earlyStopMod);

    static native int trainFromBuffer(long sessionPtr,int batch_size,int epoches,int earlyStopMod);

   static native int[] getSeralizeFeaturesMap(long sessionPtr, FlatBufferBuilder builder);

   static native Map<String,float[]> getFeaturesMap(long sessionPtr);

   static native int updateFeatures(long sessionPtr,ArrayList<FeatureMap> featureMaps);

   static native int free(long sessionPtr);
}
