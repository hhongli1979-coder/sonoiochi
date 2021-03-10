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
import java.util.ArrayList;

class Train {
    static {
        System.loadLibrary("fl");
    }

    private static Train train;

    private Train() {
    }

    static synchronized Train getInstance() {
        if (train == null) {
            train = new Train();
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
     * allocate Inference or Train runtime resource
     *
     * @return
     */
    native int prepare();

    /**
     * only can be called after setting the inputs and prepare
     *
     * @return status
     */
    native int inference();

    /**
     * only can be called after setting the inputs and prepare
     *
     * @return status
     */
    native int train(int epoch, int batch_num);

    /**
     * get the features map of training model
     *
     * @param builder FlatBufferBuilder
     * @return features offset
     */
    native int[] getFeaturesMap(FlatBufferBuilder builder);

    /**
     * update the features map of training model
     *
     * @param featureMaps
     * @return status
     */
    native int updateFeatures(ArrayList<FeatureMap> featureMaps);

    /**
     * free Inference or Train runtime memory resource
     *
     * @return status
     */
    native int free();
}
