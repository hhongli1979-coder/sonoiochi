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
import mindspore.schema.FeatureMapList;
import mindspore.schema.RequestUpdateModel;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.Map;
import java.util.TreeMap;

public  class LiteTrain {
    static {
        System.loadLibrary("fl");
    }
    private static LiteTrain train;

    private LiteTrain() {
    }
    public static synchronized LiteTrain getInstance() {
        if (train == null) {
            train = new LiteTrain();
        }
        return train;
    }


    /**
     * set the Inference set or Train set
     *
     * @param fileSet   input binary file path which format is NHWC
     * @param batch_num binary file batch num
     * @return
     */
    native int setInput(String fileSet, int batch_num);

    /**
     * inference
     *
     * @return status
     */
    public native float inference(String modelName,int batch_num);

    /**
     * train
     *
     * @return status
     */
    public native int train(String modelName, int batch_num,int iterations);

    /**
     * get the features map of training model
     *
     * @param builder FlatBufferBuilder
     * @return features offset
     */
   native int[] getSeralizeFeaturesMap(String modelName, FlatBufferBuilder builder);

         /**
             * get the features map of training model
             *
             * @param modelName model name
             * @return features map
             */
   native Map<String,float[]> getFeaturesMap(String modelName);

    /**
     * update the features map of training model
     *
     * @param featureMaps
     * @return status
     */
    native int updateFeatures(String modelName,ArrayList<FeatureMap> featureMaps);

    /**
     * free Inference or Train runtime memory resource
     *
     * @return status
     */
    native int free();
}
