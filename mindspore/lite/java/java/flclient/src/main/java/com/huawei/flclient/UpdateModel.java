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

import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.Map;
import java.util.logging.Logger;

import com.google.flatbuffers.FlatBufferBuilder;

import com.huawei.flclient.model.AdTrainBert;
import com.huawei.flclient.model.SessionUtil;
import com.huawei.flclient.model.TrainLenet;
import mindspore.schema.FeatureMap;
import mindspore.schema.RequestUpdateModel;
import mindspore.schema.ResponseCode;
import mindspore.schema.ResponseUpdateModel;

public class UpdateModel {
    static {
        System.loadLibrary("mindspore-lite-jni");
    }

    class RequestUpdateModelBuilder {
        private RequestUpdateModel requestUM;
        private FlatBufferBuilder builder;
        private int fmOffset = 0;
        private int nameOffset = 0;
        private int idOffset = 0;
        private int timestampOffset = 0;
        private int iteration = 0;
        private EncryptLevel encryptLevel = EncryptLevel.NotEncrypt;

        public RequestUpdateModelBuilder(EncryptLevel encryptLevel) {
            builder = new FlatBufferBuilder();
            this.encryptLevel = encryptLevel;
        }

        public RequestUpdateModelBuilder flName(String name) {
            this.nameOffset = this.builder.createString(name);
            return this;
        }

        public RequestUpdateModelBuilder time() {
            Date date = new Date();
            long time = date.getTime();
            this.timestampOffset = builder.createString(String.valueOf(time));
            return this;
        }

        public RequestUpdateModelBuilder iteration(int iteration) {
            this.iteration = iteration;
            return this;
        }

        public RequestUpdateModelBuilder id(String id) {
            this.idOffset = this.builder.createString(id);
            return this;
        }

        public RequestUpdateModelBuilder featuresmap(SecureProtocol secureProtocol, int trainDataSize) {
            ArrayList<String> encryptFeatureName = secureProtocol.getEncryptFeatureName();
            switch (encryptLevel) {
                case PWEncrypt:
                    try {
                        int[] fmOffsetsPW = secureProtocol.pwMaskModel(builder, trainDataSize);
                        this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsetsPW);
                        logger.info(Common.addTag("[Encrypt] pairwise mask model ok!"));
                        return this;
                    } catch (Exception e) {
                        logger.severe("[Encrypt] catch error in maskModel: catch Exception");
                    }
                case DPEncrypt:
                    try {
                        int[] fmOffsetsPW = secureProtocol.dpMaskModel(builder, trainDataSize);
                        this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsetsPW);
                        logger.info(Common.addTag("[Encrypt] DP mask model ok!"));
                        return this;
                    } catch (Exception e) {
                        logger.severe(Common.addTag("[Encrypt] catch error in maskModel: " + e.getMessage()));
                    }
                case NotEncrypt:
                default:
                    Map<String, float[]> map = new HashMap<String, float[]>();
                    if (flParameter.getFlName().equals("adbert")) {
                        logger.info(Common.addTag("[updateModel] serialize feature map for " + flParameter.getFlName()));
                        AdTrainBert adTrainBert = AdTrainBert.getInstance();
                        map = SessionUtil.convertTensorToFeatures(SessionUtil.getFeatures(adTrainBert.getTrainSession()));
                    } else if (flParameter.getFlName().equals("lenet")){
                        logger.info(Common.addTag("[updateModel] serialize feature map for " + flParameter.getFlName()));
                        TrainLenet trainLenet = TrainLenet.getInstance();
                        map = SessionUtil.convertTensorToFeatures(SessionUtil.getFeatures(trainLenet.getTrainSession()));
                    }
                    int featureSize = encryptFeatureName.size();
                    int[] fmOffsets = new int[featureSize];
                    for (int i = 0; i < featureSize; i++) {
                        String key = encryptFeatureName.get(i);
                        float[] data = map.get(key);
                        logger.info(Common.addTag("[updateModel build featuresMap] feature name: " + key + " feature size: " + data.length));
                        for (int j = 0; j < data.length; j++) {
                            float rawData = data[j];
                            data[j] = data[j] * trainDataSize;
                        }
                        int featureName = builder.createString(key);
                        int weight = FeatureMap.createDataVector(builder, data);
                        int featureMap = FeatureMap.createFeatureMap(builder, featureName, weight);
                        fmOffsets[i] = featureMap;
                    }
                    this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsets);
                    return this;
            }
        }

        public byte[] build() {
            RequestUpdateModel.startRequestUpdateModel(this.builder);
            RequestUpdateModel.addFlName(builder, nameOffset);
            RequestUpdateModel.addFlId(this.builder, idOffset);
            RequestUpdateModel.addTimestamp(builder, this.timestampOffset);
            RequestUpdateModel.addIteration(builder, this.iteration);
            RequestUpdateModel.addFeatureMap(builder, this.fmOffset);
            int root = RequestUpdateModel.endRequestUpdateModel(builder);
            builder.finish(root);
            return builder.sizedByteArray();
        }
    }
    private static final Logger logger = Logger.getLogger(UpdateModel.class.toString());
    private FLParameter flParameter = FLParameter.getInstance();
    private String nextRequestTime;
    private static UpdateModel updateModel;

    private UpdateModel() {
    }

    public static synchronized UpdateModel getInstance() {
        if (updateModel == null) {
            updateModel = new UpdateModel();
        }
        return updateModel;
    }

    public String getNextRequestTime() {
        return nextRequestTime;
    }

    public byte[] getRequestUpdateFLJob(int iteration, SecureProtocol secureProtocol, int trainDataSize) {
        RequestUpdateModelBuilder builder = new RequestUpdateModelBuilder(flParameter.getEncryptLevel());
        return builder.flName(flParameter.getFlName()).time().id(flParameter.getFlID()).featuresmap(secureProtocol, trainDataSize).iteration(iteration).build();
    }

    public FLClientStatus doResponse(ResponseUpdateModel response) {
        logger.info(Common.addTag("[updateModel] ==========updateModel response================"));
        logger.info(Common.addTag("[updateModel] ==========retcode: " + response.retcode()));
        logger.info(Common.addTag("[updateModel] ==========reason: " + response.reason()));
        logger.info(Common.addTag("[updateModel] ==========next request time: " + response.nextReqTime()));
        nextRequestTime = response.nextReqTime();
        switch (response.retcode()) {
            case (ResponseCode.SUCCEED):
                logger.info(Common.addTag("[updateModel] updateModel success"));
                return FLClientStatus.SUCCESS;
            case (ResponseCode.OutOfTime):
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                logger.warning(Common.addTag("[updateModel] catch RequestError or SystemError"));
                return FLClientStatus.FAILED;
            default:
                logger.severe(Common.addTag("[updateModel]the return <retcode> from server is invalid: " + response.retcode()));
                return FLClientStatus.FAILED;
        }
    }
}
