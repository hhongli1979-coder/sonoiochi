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

import java.util.Date;

import com.google.flatbuffers.FlatBufferBuilder;

import mindspore.schema.RequestUpdateModel;
import mindspore.schema.ResponseCode;
import mindspore.schema.ResponseUpdateModel;

public class UpdateModel {
    static {
        System.loadLibrary("fl");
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

       public RequestUpdateModelBuilder microFeaturesmap(SecureProtocol secureProtocol) {
           switch (encryptLevel) {
               case PWEncrypt:
                   try {
                       int[] fmOffsetsPW = secureProtocol.microPwMaskModel(builder);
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
                       int[] fmOffsetsPW = secureProtocol.microDPMaskModel(builder);
                       this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsetsPW);
                       System.out.println("[Encrypt] DP mask model ok!");
                       return this;
                   } catch (Exception e) {
                       System.out.println("[Encrypt] catch error in maskModel");
                       e.printStackTrace();
                   }
               case NotEncrypt:
               default:
                   Train train = Train.getInstance();
                   int[] fmOffsets = train.getFeaturesMap(this.builder);
                   this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsets);
                   System.out.println("[Encrypt] don't  mask model");
                   return this;
           }

       }

        public RequestUpdateModelBuilder featuresmap(String modelName, SecureProtocol secureProtocol) {
            switch (encryptLevel) {
                case PWEncrypt:
                    try {
                        int[] fmOffsetsPW = secureProtocol.pwMaskModel(builder, modelName);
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
                        int[] fmOffsetsPW = secureProtocol.dpMaskModel(builder, modelName);
                        this.fmOffset = RequestUpdateModel.createFeatureMapVector(builder, fmOffsetsPW);
                        System.out.println("[Encrypt] DP mask model ok!");
                        return this;
                    } catch (Exception e) {
                        System.out.println("[Encrypt] catch error in maskModel");
                        e.printStackTrace();
                    }
                case NotEncrypt:
                default:
                    LiteTrain train = LiteTrain.getInstance();
                    int[] fmOffsets = train.getSeralizeFeaturesMap(modelName, this.builder);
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

    private static UpdateModel updateModel;

    private UpdateModel() {
    }

    public static synchronized UpdateModel getInstance() {
        if (updateModel == null) {
            updateModel = new UpdateModel();
        }
        return updateModel;
    }

    public byte[] microGetRequestUpdateFLJob(EncryptLevel encryptLevel, String name, String id, int iteration, SecureProtocol secureProtocol) {
        RequestUpdateModelBuilder builder = new RequestUpdateModelBuilder(encryptLevel);
        return builder.flName(name).time().id(id).microFeaturesmap(secureProtocol).iteration(iteration).build();
    }

    public byte[] getRequestUpdateFLJob(EncryptLevel encryptLevel, String name, String id, int iteration, SecureProtocol secureProtocol) {
        RequestUpdateModelBuilder builder = new RequestUpdateModelBuilder(encryptLevel);
        return builder.flName(name).time().id(id).featuresmap(name, secureProtocol).iteration(iteration).build();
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
