package com.huawei.flclient;

import java.awt.*;
import java.util.ArrayList;
import java.util.Date;

import com.google.flatbuffers.FlatBufferBuilder;

import mindspore.schema.FeatureMap;
import mindspore.schema.RequestGetModel;
import mindspore.schema.ResponseCode;
import mindspore.schema.ResponseGetModel;

public class GetModel {
    static {
        System.loadLibrary("fl");
    }

    class RequestGetModelBuilder {
        private FlatBufferBuilder builder;
        private int nameOffset = 0;
        private int iteration = 0;
        private int timestampOffset = 0;

        public RequestGetModelBuilder() {
            builder = new FlatBufferBuilder();
        }

        public RequestGetModelBuilder flName(String name) {
            this.nameOffset = this.builder.createString(name);
            return this;
        }

        public RequestGetModelBuilder time() {
            Date date = new Date();
            long time = date.getTime();
            this.timestampOffset = builder.createString(String.valueOf(time));
            return this;
        }

        public RequestGetModelBuilder iteration(int iteration) {
            this.iteration = iteration;
            return this;
        }

        public byte[] build() {
            int root = RequestGetModel.createRequestGetModel(this.builder, nameOffset, iteration, timestampOffset);
            builder.finish(root);
            return builder.sizedByteArray();
        }
    }

    private static GetModel getModel;

    private GetModel() {
    }

    public static GetModel getInstance() {
        if (getModel == null) {
            getModel = new GetModel();
        }
        return getModel;
    }

    public byte[] getRequestGetModel(String name, int iteration) {
        RequestGetModelBuilder builder = new RequestGetModelBuilder();
        return builder.iteration(iteration).flName(name).time().build();
    }

    public FLClientStatus microDoResponse(ResponseGetModel responseDataBuf) {
        //Debug code
        System.out.println("[getModel] ==========get model content is:================");
        System.out.println("[getModel] ==========retcode: " + responseDataBuf.retcode());
        System.out.println("[getModel] ==========reason: " + responseDataBuf.reason());
        System.out.println("[getModel] ==========iteration: " + responseDataBuf.iteration());
        System.out.println("[getModel] ==========time: " + responseDataBuf.timestamp());

        int retcode = responseDataBuf.retcode();
        switch (retcode) {
            case (ResponseCode.SUCCEED):
                System.out.println("[getModel] getModel success");
                int num = responseDataBuf.featureMapLength();
                ArrayList<FeatureMap> fms = new ArrayList<FeatureMap>();
                for (int i = 0; i < num; i++) {
                    FeatureMap feature = responseDataBuf.featureMap(i);
                    fms.add(feature);
                    System.out.println("get [" + i + "] " + feature.weightFullname() + ", elenums: " + feature.dataLength());
                }
                Train train = Train.getInstance();
                train.updateFeatures(fms);
                return FLClientStatus.SUCCESS;
            case (ResponseCode.SucNotReady):
                System.out.println("[getModel] server is not ready now: need wait and request getModel again");
                return FLClientStatus.WAIT;
            case (ResponseCode.OutOfTime):
                System.out.println("[getModel] out of time: need wait and request startFLJob again");
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                System.out.println("[getModel] catch RequestError or SystemError");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[getModel] unsolved error code");
                return FLClientStatus.FAILED;
        }
    }

    public FLClientStatus doResponse(String modelName,ResponseGetModel responseDataBuf) {
        //Debug code
        System.out.println("[getModel] ==========get model content is:================");
        System.out.println("[getModel] ==========retcode: " + responseDataBuf.retcode());
        System.out.println("[getModel] ==========reason: " + responseDataBuf.reason());
        System.out.println("[getModel] ==========iteration: " + responseDataBuf.iteration());
        System.out.println("[getModel] ==========time: " + responseDataBuf.timestamp());

        int retcode = responseDataBuf.retcode();
        switch (retcode) {
            case (ResponseCode.SUCCEED):
                System.out.println("[getModel] getModel success");
                int num = responseDataBuf.featureMapLength();
                ArrayList<FeatureMap> fms = new ArrayList<FeatureMap>();
                for (int i = 0; i < num; i++) {
                    FeatureMap feature = responseDataBuf.featureMap(i);
                    fms.add(feature);
                    System.out.println("get [" + i + "] " + feature.weightFullname() + ", elenums: " + feature.dataLength());
                }
                LiteTrain train = LiteTrain.getInstance();
                train.updateFeatures(modelName,fms);
                return FLClientStatus.SUCCESS;
            case (ResponseCode.SucNotReady):
                System.out.println("[getModel] server is not ready now: need wait and request getModel again");
                return FLClientStatus.WAIT;
            case (ResponseCode.OutOfTime):
                System.out.println("[getModel] out of time: need wait and request startFLJob again");
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                System.out.println("[getModel] catch RequestError or SystemError");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[getModel] unsolved error code");
                return FLClientStatus.FAILED;
        }

    }

}
