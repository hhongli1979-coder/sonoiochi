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

    public FlatBufferBuilder FeatureMapBuilder(String modelName){
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int[] fmOffsets = getSeralizeFeaturesMap(modelName,builder);
        int fmOffset = FeatureMapList.createFeatureMapVector(builder, fmOffsets);
        RequestUpdateModel.startRequestUpdateModel(builder);
        RequestUpdateModel.addFlName(builder, 0);
        RequestUpdateModel.addFlId(builder, 0);
        RequestUpdateModel.addTimestamp(builder, 0);
        RequestUpdateModel.addIteration(builder, 0);
        RequestUpdateModel.addFeatureMap(builder, fmOffset);
        int root = RequestUpdateModel.endRequestUpdateModel(builder);
        builder.finish(root);
        return builder;
    }

    public Map deserializeFeatureMap(String modelName) {
        Map<String, float[]> map = new TreeMap<>();
        FlatBufferBuilder featureBuilder = FeatureMapBuilder(modelName);
        ByteBuffer buf = featureBuilder.dataBuffer();
        RequestUpdateModel dataBuf = RequestUpdateModel.getRootAsRequestUpdateModel(buf);
        int featureSize = dataBuf.featureMapLength();
        for (int i = 0; i < featureSize; i++) {
            FeatureMap featureMap = dataBuf.featureMap(i);
            String dataName = featureMap.weightFullname();
            int dataLen = featureMap.dataLength();
            float[] weights = new float[dataLen];
            if ((dataName.indexOf("Default") < 0) && (dataName.indexOf("nhwc") < 0) && (dataName.indexOf("moment") < 0) && (dataName.indexOf("learning") < 0)) {
                System.out.println("[train] before sort-->feature name: " + featureMap.weightFullname() + " feature size: " + dataLen);
                for (int j = 0; j < dataLen; j++) {
                    float weight = featureMap.data(j);
                    weights[j] = weight;
                }
                map.put(dataName, weights);
            }
        }
        // todo for test
        Iterator<String> iterator = map.keySet().iterator();
        while (iterator.hasNext()) {
            String key = iterator.next();
            System.out.println("[train] after sort-->feature name: " + key + " feature size: " + map.get(key).length);
        }
        return map;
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
