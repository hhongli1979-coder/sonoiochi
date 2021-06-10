package com.huawei.flclient;

import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.Map;
import java.util.logging.Logger;

import com.google.flatbuffers.FlatBufferBuilder;

import com.huawei.flclient.model.AdInferBert;
import com.huawei.flclient.model.AdTrainBert;
import com.huawei.flclient.model.SessionUtil;
import com.huawei.flclient.model.TrainLenet;
import mindspore.schema.*;

public class GetModel {
    static {
        System.loadLibrary("mindspore-lite-jni");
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

    private static final Logger logger = Logger.getLogger(GetModel.class.toString());
    private static GetModel getModel;

    private GetModel() {
    }

    private FLParameter flParameter = FLParameter.getInstance();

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



    private FLClientStatus parseResponseAdbert(ResponseGetModel responseDataBuf) {
        int fmCount = responseDataBuf.featureMapLength();
        ArrayList<FeatureMap> albertFeatureMaps = new ArrayList<FeatureMap>();
        ArrayList<FeatureMap> inferFeatureMaps = new ArrayList<FeatureMap>();
        for (int i = 0; i < fmCount; i++) {
            FeatureMap feature = responseDataBuf.featureMap(i);
            String featureName = feature.weightFullname();
            if (flParameter.getAlbertWeightName().contains(featureName)) {
                albertFeatureMaps.add(feature);
                inferFeatureMaps.add(feature);
            } else if(flParameter.getClassifierWeightName().contains(featureName)) {
                inferFeatureMaps.add(feature);
            } else {
                continue;
            }
            logger.info(Common.addTag("[getModel] weightFullname: " + feature.weightFullname() + ", weightLength: " + feature.dataLength()));
        }
        if (true) {
            logger.info(Common.addTag("[getModel] ----------------loading weight into inference model-----------------"));
            AdInferBert adInferBert = AdInferBert.getInstance();
            SessionUtil.updateFeatures(adInferBert.getTrainSession(), flParameter.getInferModelPath(), inferFeatureMaps);
            logger.info(Common.addTag("[getModel] ----------------loading weight into train model-----------------"));
            AdTrainBert adTrainBert = AdTrainBert.getInstance();
            SessionUtil.updateFeatures(adTrainBert.getTrainSession(), flParameter.getTrainModelPath(), albertFeatureMaps);
        }
        return FLClientStatus.SUCCESS;
    }

    private FLClientStatus parseResponseLenet(ResponseGetModel responseDataBuf) {
        int fmCount = responseDataBuf.featureMapLength();
        ArrayList<FeatureMap> featureMaps = new ArrayList<FeatureMap>();
        for (int i = 0; i < fmCount; i++) {
            FeatureMap feature = responseDataBuf.featureMap(i);
            String featureName = feature.weightFullname();
            featureMaps.add(feature);
            logger.info(Common.addTag("[getModel] weightFullname: " + featureName + ", weightLength: " + feature.dataLength()));
        }
        if (true) {
            logger.info(Common.addTag("[getModel] ----------------loading weight into model-----------------"));
            TrainLenet trainLenet = TrainLenet.getInstance();
            SessionUtil.updateFeatures(trainLenet.getTrainSession(), flParameter.getTrainModelPath(), featureMaps);
        }
        return FLClientStatus.SUCCESS;
    }


    public FLClientStatus doResponse(ResponseGetModel responseDataBuf) {
        logger.info(Common.addTag("[getModel] ==========get model content is:================"));
        logger.info(Common.addTag("[getModel] ==========retcode: " + responseDataBuf.retcode()));
        logger.info(Common.addTag("[getModel] ==========reason: " + responseDataBuf.reason()));
        logger.info(Common.addTag("[getModel] ==========iteration: " + responseDataBuf.iteration()));
        logger.info(Common.addTag("[getModel] ==========time: " + responseDataBuf.timestamp()));

        int retcode = responseDataBuf.retcode();
        switch (retcode) {
            case (ResponseCode.SUCCEED):
                logger.info(Common.addTag("[getModel] getModel response success"));
                if (flParameter.getServerMod().equals(ServerMod.HYBRID_TRAINING.toString())) {
                    logger.info(Common.addTag("[getModel] into <parseResponseAdbert>"));
                    parseResponseAdbert(responseDataBuf);
                }
                else if (flParameter.getServerMod().equals(ServerMod.FEDERATED_LEARNING.toString())){
                    logger.info(Common.addTag("[getModel] into <parseResponseLenet>"));
                    parseResponseLenet(responseDataBuf);
                }
                return FLClientStatus.SUCCESS;
            case (ResponseCode.SucNotReady):
                logger.info(Common.addTag("[getModel] server is not ready now: need wait and request getModel again"));
                return FLClientStatus.WAIT;
            case (ResponseCode.OutOfTime):
                logger.info(Common.addTag("[getModel] out of time: need wait and request startFLJob again"));
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                logger.warning(Common.addTag("[getModel] catch RequestError or SystemError"));
                return FLClientStatus.FAILED;
            default:
                logger.severe(Common.addTag("[getModel] the return <retcode> from server is invalid: " + retcode));
                return FLClientStatus.FAILED;
        }

    }

}
