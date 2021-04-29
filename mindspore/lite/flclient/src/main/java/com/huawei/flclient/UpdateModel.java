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
import java.util.Map;

import com.google.flatbuffers.FlatBufferBuilder;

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

        public RequestUpdateModelBuilder featuresmap(String modelPath, SecureProtocol secureProtocol, int trainDataSize) {
            ArrayList<String> encryptFeatureName = secureProtocol.getEncryptFeatureName();
            switch (encryptLevel) {
                case PWEncrypt:
                    try {
                        int[] fmOffsetsPW = secureProtocol.pwMaskModel(builder, modelPath, trainDataSize);
                        this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsetsPW);
                        System.out.println("[Encrypt] pairwise mask model ok!");
                        return this;
                    } catch (Exception e) {
                        System.out.println("[Encrypt] catch error in maskModel");
                        e.printStackTrace();
                    }
                case DPEncrypt:
                    // todo jxl in secureProtocol.dpMaskModel()
                    try {
                        int[] fmOffsetsPW = secureProtocol.dpMaskModel(builder, modelPath, trainDataSize);
                        this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsetsPW);
                        System.out.println("[Encrypt] DP mask model ok!");
                        return this;
                    } catch (Exception e) {
                        System.out.println("[Encrypt] catch error in maskModel");
                        e.printStackTrace();
                    }
                case NotEncrypt:
                default:
                    LiteTrain liteTrain = LiteTrain.getInstance();
                    Map<String, float[]> map = liteTrain.getFeaturesMap();
                    int featureSize = encryptFeatureName.size();
                    int[] fmOffsets = new int[featureSize];
                    for (int i = 0; i < featureSize; i++) {
                        String key = encryptFeatureName.get(i);
                        float[] data = map.get(key);
                        System.out.println("[updateModel build featuresMap] feature name: " + key + " feature size: " + data.length);
                        for (int j = 0; j < data.length; j++) {
                            float rawData = data[j];
                            data[j] = data[j] * trainDataSize;
                            if (j <= 10) {
                                System.out.print("[updateModel build featuresMap] <rawData>: " + rawData);
                                System.out.print("[updateModel build featuresMap] <rawData * trainDataSize>: " + data[j]);
                                System.out.println();
                            }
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

    private FLParameter flParameter = FLParameter.getInstance();
    private static UpdateModel updateModel;

    private UpdateModel() {
    }

    public static synchronized UpdateModel getInstance() {
        if (updateModel == null) {
            updateModel = new UpdateModel();
        }
        return updateModel;
    }

    public byte[] getRequestUpdateFLJob(int iteration, SecureProtocol secureProtocol, int trainDataSize) {
        RequestUpdateModelBuilder builder = new RequestUpdateModelBuilder(flParameter.getEncryptLevel());
        return builder.flName(flParameter.getFlName()).time().id(flParameter.getFlID()).featuresmap(flParameter.getModelPath(), secureProtocol, trainDataSize).iteration(iteration).build();
    }

    public FLClientStatus doResponse(ResponseUpdateModel response) {
        System.out.println("[updateModel] ==========updateModel response================");
        System.out.println("[updateModel] ==========retcode: " + response.retcode());
        System.out.println("[updateModel] ==========reason: " + response.reason());
        System.out.println("[updateModel] ==========time: " + response.timestamp());
        switch (response.retcode()) {
            case (ResponseCode.SUCCEED):
            case (ResponseCode.SucNotReady):
                System.out.println("[updateModel] updateModel success");
                return FLClientStatus.SUCCESS;
            case (ResponseCode.OutOfTime):
                System.out.println("[updateModel] out of time: need wait and request startFLJob again");
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                System.out.println("[updateModel] catch RequestError or SystemError");
                return FLClientStatus.FAILED;
            default:
                return FLClientStatus.FAILED;
        }
    }
}
