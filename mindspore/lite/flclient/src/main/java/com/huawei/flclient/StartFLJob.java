package com.huawei.flclient;

import java.util.ArrayList;
import java.util.Date;

import com.google.flatbuffers.FlatBufferBuilder;

import mindspore.schema.FeatureMap;
import mindspore.schema.RequestFLJob;
import mindspore.schema.ResponseCode;
import mindspore.schema.ResponseFLJob;

public class StartFLJob {
    static {
        System.loadLibrary("fl");
    }

    class RequestStartFLJobBuilder {
        private RequestFLJob requestFLJob;
        private FlatBufferBuilder builder;
        private int nameOffset = 0;
        private int iteration = 0;
        private int dataSize = 0;
        private int timestampOffset = 0;
        private int idOffset = 0;

        public RequestStartFLJobBuilder() {
            builder = new FlatBufferBuilder();
        }

        public RequestStartFLJobBuilder flName(String name) {
            this.nameOffset = this.builder.createString(name);
            return this;
        }

        public RequestStartFLJobBuilder id(String id) {
            this.idOffset = this.builder.createString(id);
            return this;
        }

        public RequestStartFLJobBuilder time() {
            Date date = new Date();
            long time = date.getTime();
            this.timestampOffset = builder.createString(String.valueOf(time));
            return this;
        }

        public RequestStartFLJobBuilder dataSize(int dataSize) {
            // temp code need confirm
            this.dataSize = dataSize;
            System.out.println("[startFLJob] the train data size: " + dataSize);
            return this;
        }

        public RequestStartFLJobBuilder iteration(int iteration) {
            this.iteration = iteration;
            return this;
        }

        public byte[] build() {
            int root = RequestFLJob.createRequestFLJob(this.builder, this.nameOffset, this.idOffset, this.iteration, this.dataSize, this.timestampOffset);
            builder.finish(root);
            return builder.sizedByteArray();
        }
    }

    private static StartFLJob startFLJob;

    private FLClientStatus status;

    private int featureSize;

    private StartFLJob() {

    }

    public static StartFLJob getInstance() {
        if (startFLJob == null) {
            startFLJob = new StartFLJob();
        }
        return startFLJob;
    }

    public byte[] getRequestStartFLJob(String name, String id, int dataSize, int iteration) {
        RequestStartFLJobBuilder builder = new RequestStartFLJobBuilder();
        return builder.flName(name).time().id(id).dataSize(dataSize).iteration(iteration).build();
    }

    public int getFeatureSize() {
        return featureSize;
    }

    private FLClientStatus microParseResponse(ResponseFLJob flJob) {
        int fmCount = flJob.featureMapLength();
        ArrayList<FeatureMap> featureMaps = new ArrayList<FeatureMap>();
        for (int i = 0; i < fmCount; i++) {
            FeatureMap feature = flJob.featureMap(i);
            featureMaps.add(feature);
            System.out.println("get [" + i + "] " + feature.weightFullname() + ", elenums: " + feature.dataLength());
            featureSize += feature.dataLength();
        }
        if (true) {
            Train train = Train.getInstance();
            train.updateFeatures(featureMaps);       // load featureMaps to model
        }
        return FLClientStatus.SUCCESS;
    }

    private FLClientStatus parseResponse(String modelName,ResponseFLJob flJob) {
        int fmCount = flJob.featureMapLength();
        ArrayList<FeatureMap> featureMaps = new ArrayList<FeatureMap>();
        for (int i = 0; i < fmCount; i++) {
            FeatureMap feature = flJob.featureMap(i);
            featureMaps.add(feature);
            System.out.println("get [" + i + "] " + feature.weightFullname() + ", elenums: " + feature.dataLength());
            featureSize += feature.dataLength();
        }
        if (true) {
            LiteTrain train = LiteTrain.getInstance();
            train.updateFeatures(modelName,featureMaps);       // load featureMaps to model
        }
        return FLClientStatus.SUCCESS;
    }
    public FLClientStatus microDoResponse(ResponseFLJob flJob) {
        System.out.println("[startFLJob] return code: " + flJob.retcode());
        System.out.println("[startFLJob] reason: " + flJob.reason());
        System.out.println("[startFLJob] iteration: " + flJob.iteration());
        System.out.println("[startFLJob] is selected: " + flJob.isSelected());
        System.out.println("[startFLJob] next request time: " + flJob.nextReqTime());

        // skip mind ir
        System.out.println("[startFLJob] timestamp: " + flJob.timestamp());
        int retcode = flJob.retcode();

        switch (retcode) {
            case (ResponseCode.SUCCEED):
                microParseResponse(flJob);
                return FLClientStatus.SUCCESS;
            case (ResponseCode.OutOfTime):
//            case (ResponseCode.NotSelected):     // todo: need add to fl_job.fbs
                return FLClientStatus.RESTRAT;
            case (ResponseCode.SucNotMatch):
            case (ResponseCode.SucNotReady):
                System.out.println("[startFLJob] catch SucNotMatch or SystemError");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[startFLJob] nresolved error code");
                return FLClientStatus.FAILED;
        }
    }

    public FLClientStatus doResponse(String modelName,ResponseFLJob flJob) {
        System.out.println("[startFLJob] return code: " + flJob.retcode());
        System.out.println("[startFLJob] reason: " + flJob.reason());
        System.out.println("[startFLJob] iteration: " + flJob.iteration());
        System.out.println("[startFLJob] is selected: " + flJob.isSelected());
        System.out.println("[startFLJob] next request time: " + flJob.nextReqTime());

        // skip mind ir
        System.out.println("[startFLJob] timestamp: " + flJob.timestamp());
        int retcode = flJob.retcode();

        switch (retcode) {
            case (ResponseCode.SUCCEED):
                parseResponse(modelName,flJob);
                return FLClientStatus.SUCCESS;
            case (ResponseCode.OutOfTime):
//            case (ResponseCode.NotSelected):     // todo: need add to fl_job.fbs
                return FLClientStatus.WAIT;
            case (ResponseCode.SucNotMatch):
            case (ResponseCode.SucNotReady):
                System.out.println("[startFLJob] catch RequestError or SystemError");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[startFLJob] nresolved error code");
                return FLClientStatus.FAILED;
        }
    }

    public FLClientStatus getStatus() {
        return this.status;
    }
}
