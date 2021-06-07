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

import com.huawei.flclient.cipher.BaseUtil;
import com.huawei.flclient.model.AdInferBert;
import com.huawei.flclient.model.AdTrainBert;
import com.huawei.flclient.model.SessionUtil;
import com.huawei.flclient.model.TrainLenet;
import com.huawei.flclient.pki.PkiBean;
import com.huawei.flclient.pki.PkiUtil;

import mindspore.schema.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Date;
import java.util.HashMap;
import java.util.Map;
import java.util.TreeMap;
import java.util.logging.Logger;

public class FLLiteClient {
    private static final Logger logger = Logger.getLogger(FLLiteClient.class.toString());
    private FLCommunication flCommunication;

    private FLClientStatus status;
    private int retcode;

    private static int iteration = 0;
    private int iterations = 1;
    private int epochs = 1;
    private int batchSize = 16;
    private int minSecretNum;
    private byte[] prime;
    private int featureSize;
    private int trainDataSize;
    private double dpEps = 100;
    private double dpDelta = 0.01;
    private double dpNormClip = 2.0;

    private FLParameter flParameter = FLParameter.getInstance();
    private SecureProtocol secureProtocol = new SecureProtocol();
    private static Map<String, float[]> mapBeforeTrain;
    private String nextRequestTime;

    public FLLiteClient() {
        flCommunication = FLCommunication.getInstance();
    }

    public int setGlobalParameters(ResponseFLJob flJob) {
        FLPlan flPlan = flJob.flPlanConfig();
        if (flPlan != null) {
            iterations = flPlan.iterations();
            epochs = flPlan.epochs();
            batchSize = flPlan.miniBatch();
            String serverMod = flPlan.serverMode();
            flParameter.setServerMod(serverMod);
            logger.info(Common.addTag("[startFLJob] GlobalParameters <serverMod> from server: " + serverMod));
            if (flParameter.getServerMod().equals(ServerMod.HYBRID_TRAINING.toString())) {
                logger.info(Common.addTag("[startFLJob] set <batchSize> for AdTrainBert: " + batchSize));
                AdTrainBert adTrainBert = AdTrainBert.getInstance();
                adTrainBert.setBatchSize(batchSize);
            } else if(flParameter.getServerMod().equals(ServerMod.FEDERATED_LEARNING.toString())) {
                logger.info(Common.addTag("[startFLJob] set <batchSize> for TrainLenet: " + batchSize));
                TrainLenet trainLenet = TrainLenet.getInstance();
                trainLenet.setBatchSize(batchSize);
            }
            logger.info(Common.addTag("[startFLJob] GlobalParameters <iterations> from server: " + iterations));
            logger.info(Common.addTag("[startFLJob] GlobalParameters <epochs> from server: " + epochs));
            logger.info(Common.addTag("[startFLJob] GlobalParameters <batchSize> from server: " + batchSize));
            CipherPublicParams cipherPublicParams = flPlan.cipher();
            String encryptLevel = EncryptLevel.NotEncrypt.toString();
            flParameter.setEncryptLevel(encryptLevel);
            logger.info(Common.addTag("[startFLJob] GlobalParameters <encryptLevel> from server: " + encryptLevel));
            switch (flParameter.getEncryptLevel()) {
                case PWEncrypt:
                    minSecretNum = cipherPublicParams.t();
                    int primeLength = cipherPublicParams.primeLength();
                    prime = new byte[primeLength];
                    for (int i = 0; i < primeLength; i++) {
                        prime[i] = (byte) cipherPublicParams.prime(i);
                    }
                    logger.info(Common.addTag("[startFLJob] GlobalParameters <minSecretNum> from server: " + minSecretNum));
                    logger.info(Common.addTag("[Encrypt] the prime from server: " + BaseUtil.byte2HexString(prime)));
                case DPEncrypt:
                    dpEps = cipherPublicParams.dpEps();
                    dpDelta = cipherPublicParams.dpDelta();
                    dpNormClip = cipherPublicParams.dpNormClip();
                    logger.info(Common.addTag("[startFLJob] GlobalParameters <dpEps> from server: " + dpEps));
                    logger.info(Common.addTag("[startFLJob] GlobalParameters <dpDelta> from server: " + dpDelta));
                    logger.info(Common.addTag("[startFLJob] GlobalParameters <dpNormClip> from server: " + dpNormClip));
                    break;
                default:
                    logger.info(Common.addTag("[startFLJob] NotEncrypt, do not set parameter for Encrypt"));
            }
        } else {
            logger.severe(Common.addTag("[startFLJob] the FLPlan get from server is null"));
            return -1;
        }
        return 0;
    }

    public int getRetcode() {
        return retcode;
    }

    public int getIteration() {
        return iteration;
    }

    public int getIterations() {
        return iterations;
    }

    public int getEpochs() {
        return epochs;
    }

    public int getBatchSize() {
        return batchSize;
    }

    public String getNextRequestTime() {
        return nextRequestTime;
    }

    public void setNextRequestTime(String nextRequestTime) {
        this.nextRequestTime = nextRequestTime;
    }

    public void setTrainDataSize(int trainDataSize) {
        this.trainDataSize = trainDataSize;
    }


    public FLClientStatus checkStatus() {
        return this.status;
    }



    public FLClientStatus startFLJob() {
        logger.info(Common.addTag("[startFLJob] ====================================Verify server===================================="));
        String url = Common.generateUrl(flParameter.isUseElb(), flParameter.getIp(), flParameter.getPort(), flParameter.getServerNum());
        logger.info(Common.addTag("[startFLJob] ==============startFLJob url: " + url + "=============="));
        StartFLJob startFLJob = StartFLJob.getInstance();

        Date date = new Date();
        long time = date.getTime();

        byte[] msg = startFLJob.getRequestStartFLJob(trainDataSize, iteration, time);
        try {
            long start = Common.startTime("single startFLJob");
            logger.info(Common.addTag("[startFLJob] the request message length: " + msg.length));
            byte[] message = flCommunication.syncRequest(url + "/startFLJob", msg);
            if (Common.isAutoscaling(message, flParameter.getAutoscalingTag())) {
                logger.info(Common.addTag("[startFLJob] The cluster is in safemode, need wait some time and request again"));
                status = FLClientStatus.WAIT;
                return status;
            }
            logger.info(Common.addTag("[startFLJob] the response message length: " + message.length));
            Common.endTime(start, "single startFLJob");
            ByteBuffer buffer = ByteBuffer.wrap(message);
            ResponseFLJob responseDataBuf = ResponseFLJob.getRootAsResponseFLJob(buffer);
            status = judgeStartFLJob(startFLJob, responseDataBuf);
            retcode = responseDataBuf.retcode();
        } catch (IOException e) {
            logger.severe(Common.addTag("[startFLJob] unsolved error code in StartFLJob: catch IOException: " + e.getMessage()));
            status = FLClientStatus.FAILED;
            retcode = ResponseCode.RequestError;
        }
        return status;
    }

    public FLClientStatus judgeStartFLJob(StartFLJob startFLJob, ResponseFLJob responseDataBuf) {
        iteration = responseDataBuf.iteration();
        FLClientStatus response = startFLJob.doResponse(responseDataBuf);
        status = response;
        switch (response) {
            case SUCCESS:
                logger.info(Common.addTag("[startFLJob] startFLJob success"));
                featureSize = startFLJob.getFeatureSize();
                secureProtocol.setEncryptFeatureName(startFLJob.getEncryptFeatureName());
                logger.info(Common.addTag("[startFLJob] ***the feature size get in ResponseFLJob***: " + featureSize));
                int tag = setGlobalParameters(responseDataBuf);
                if (tag == -1) {
                    logger.severe(Common.addTag("[startFLJob] setGlobalParameters failed"));
                    status = FLClientStatus.FAILED;
                }
                break;
            case RESTRAT:
                nextRequestTime = responseDataBuf.nextReqTime();
                break;
            case FAILED:
                logger.severe(Common.addTag("[startFLJob] startFLJob failed"));
                break;
            default:
                logger.severe(Common.addTag("[startFLJob] failed: the response of startFLJob is out of range <SUCCESS, WAIT, FAILED, Restart>"));
                status = FLClientStatus.FAILED;
        }
        return status;
    }



    public FLClientStatus localTrain() {
        logger.info(Common.addTag("[train] ========================================================global train epoch " + iteration + "========================================================"));
        status = FLClientStatus.SUCCESS;
        retcode = ResponseCode.SUCCEED;
        if (flParameter.getFlName().equals("adbert")) {
            logger.info(Common.addTag("[train] train in adbert"));
            AdTrainBert adTrainBert = AdTrainBert.getInstance();
            int tag = adTrainBert.trainModel(flParameter.getTrainModelPath(), epochs);
            if (tag == -1) {
                logger.severe(Common.addTag("[train] unsolved error code in <adTrainBert.trainModel>"));
                status = FLClientStatus.FAILED;
                retcode = ResponseCode.RequestError;
            }
        } else if (flParameter.getFlName().equals("lenet")) {
            logger.info(Common.addTag("[train] train in lenet"));
            TrainLenet trainLenet = TrainLenet.getInstance();
            int tag = trainLenet.trainModel(flParameter.getTrainModelPath(), epochs);
            if (tag == -1) {
                logger.severe(Common.addTag("[train] unsolved error code in <trainLenet.trainModel>"));
                status = FLClientStatus.FAILED;
                retcode = ResponseCode.RequestError;
            }
        }
        return status;
    }

    public FLClientStatus updateModel() {
        String url = Common.generateUrl(flParameter.isUseElb(), flParameter.getIp(), flParameter.getPort(), flParameter.getServerNum());
        logger.info(Common.addTag("[updateModel] ==============updateModel url: " + url + "=============="));
        UpdateModel updateModelBuf = UpdateModel.getInstance();
        byte[] updateModelBuffer = updateModelBuf.getRequestUpdateFLJob(iteration, secureProtocol, trainDataSize);
        try {
            long start = Common.startTime("single updateModel");
            logger.info(Common.addTag("[updateModel] the request message length: " + updateModelBuffer.length));
            byte[] message = flCommunication.syncRequest(url + "/updateModel", updateModelBuffer);
            if (Common.isAutoscaling(message, flParameter.getAutoscalingTag())) {
                logger.info(Common.addTag("[updateModel] The cluster is in safemode, need wait some time and request again"));
                status = FLClientStatus.WAIT;
                return status;
            }
            logger.info(Common.addTag("[updateModel] the response message length: " + message.length));
            Common.endTime(start, "single updateModel");
            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseUpdateModel responseDataBuf = ResponseUpdateModel.getRootAsResponseUpdateModel(debugBuffer);
            status = updateModelBuf.doResponse(responseDataBuf);
            retcode = responseDataBuf.retcode();
            if (status == FLClientStatus.RESTRAT) {
                nextRequestTime = responseDataBuf.nextReqTime();
            }
            logger.info(Common.addTag("[updateModel] get response from server ok!"));
        } catch (IOException e) {
            logger.severe(Common.addTag("[updateModel] unsolved error code in updateModel: catch IOException: " + e.getMessage()));
            status = FLClientStatus.FAILED;
            retcode = ResponseCode.RequestError;
        }
        return status;
    }


    public FLClientStatus getModel() {
        String url = Common.generateUrl(flParameter.isUseElb(), flParameter.getIp(), flParameter.getPort(), flParameter.getServerNum());
        logger.info(Common.addTag("[getModel] ===========getModel url: " + url + "=============="));
        GetModel getModelBuf = GetModel.getInstance();
        byte[] buffer = getModelBuf.getRequestGetModel(flParameter.getFlName(), iteration);
        try {
            long start = Common.startTime("single getModel");
            logger.info(Common.addTag("[getModel] the request message length: " + buffer.length));
            byte[] message = flCommunication.syncRequest(url + "/getModel", buffer);
            if (Common.isAutoscaling(message, flParameter.getAutoscalingTag())) {
                logger.info(Common.addTag("[getModel] The cluster is in safemode, need wait some time and request again"));
                status = FLClientStatus.WAIT;
                return status;
            }
            logger.info(Common.addTag("[getModel] the response message length: " + message.length));
            Common.endTime(start, "single getModel");
            logger.info(Common.addTag("[getModel] get model request success"));
            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseGetModel responseDataBuf = ResponseGetModel.getRootAsResponseGetModel(debugBuffer);
            status = getModelBuf.doResponse(responseDataBuf);
            retcode = responseDataBuf.retcode();
            if (status == FLClientStatus.RESTRAT) {
                nextRequestTime = responseDataBuf.timestamp();
            }
            logger.info(Common.addTag("[getModel] get response from server ok!"));
        } catch (IOException e) {
            logger.severe(Common.addTag("[getModel] un sloved error code: catch IOException: " + e.getMessage()));
            status = FLClientStatus.FAILED;
            retcode = ResponseCode.RequestError;
        }
        return status;
    }

    public static synchronized Map<String, float[]> getOldMapCopy(Map<String, float[]> map) {
        if (mapBeforeTrain == null) {
            Map<String, float[]> copyMap = new TreeMap<>();
            for (String key : map.keySet()) {
                float[] data = map.get(key);
                int dataLen = data.length;
                float[] weights = new float[dataLen];
                if ((key.indexOf("Default") < 0) && (key.indexOf("nhwc") < 0) && (key.indexOf("moment") < 0) && (key.indexOf("learning") < 0)) {
                    for (int j = 0; j < dataLen; j++) {
                        float weight = data[j];
                        weights[j] = weight;
                    }
                    copyMap.put(key, weights);
                }
            }
            mapBeforeTrain = copyMap;
        } else {
            for (String key : map.keySet()) {
                float[] data = map.get(key);
                float[] copyData = mapBeforeTrain.get(key);
                int dataLen = data.length;
                if ((key.indexOf("Default") < 0) && (key.indexOf("nhwc") < 0) && (key.indexOf("moment") < 0) && (key.indexOf("learning") < 0)) {
                    for (int j = 0; j < dataLen; j++) {
                        copyData[j] = data[j];
                    }
                }
            }
        }
        return mapBeforeTrain;
    }


    public FLClientStatus getFeatureMask() {
        FLClientStatus curStatus;
        switch (flParameter.getEncryptLevel()) {
            case PWEncrypt:
                logger.info(Common.addTag("[Encrypt] creating feature mask of <" + flParameter.getEncryptLevel().toString() + ">"));
                secureProtocol.setPWParameter(iteration, minSecretNum, prime, featureSize);
                curStatus = secureProtocol.pwCreateMask();
                logger.info(Common.addTag("[Encrypt] the response of create mask for <" + flParameter.getEncryptLevel().toString() + "> : " + curStatus));
                return curStatus;
            case DPEncrypt:
                Map<String, float[]> map = new HashMap<String, float[]>();
                if(flParameter.getFlName().equals("adbert")) {
                    AdTrainBert adTrainBert = AdTrainBert.getInstance();
                    map = SessionUtil.convertTensorToFeatures(SessionUtil.getFeatures(adTrainBert.getTrainSession()));
                } else if (flParameter.getFlName().equals("lenet")){
                    TrainLenet trainLenet = TrainLenet.getInstance();
                    map = SessionUtil.convertTensorToFeatures(SessionUtil.getFeatures(trainLenet.getTrainSession()));
                }
                Map<String, float[]> copyMap = getOldMapCopy(map);
                curStatus = secureProtocol.setDPParameter(iteration, dpEps, dpDelta, dpNormClip, copyMap);
                if (curStatus != FLClientStatus.SUCCESS) {
                    logger.info(Common.addTag("---Differential privacy init failed---"));
                    return FLClientStatus.FAILED;}
                logger.info(Common.addTag("[Encrypt] set parameters for DPEncrypt!"));
                return FLClientStatus.SUCCESS;
            case NotEncrypt:
                logger.info(Common.addTag("[Encrypt] don't mask model"));
                return FLClientStatus.SUCCESS;
            default:
                logger.severe(Common.addTag("[Encrypt] The encrypt level is error, not encrypt by default"));
                return FLClientStatus.SUCCESS;
        }
    }


    public FLClientStatus unMasking() {
        FLClientStatus curStatus;
        switch (flParameter.getEncryptLevel()) {
            case PWEncrypt:
                curStatus = secureProtocol.pwUnmasking();
                logger.info(Common.addTag("[Encrypt] the response of unmasking : "+curStatus));
                return curStatus;
            case DPEncrypt:
                logger.info(Common.addTag("[Encrypt] DPEncrypt do not need unmasking"));
                return FLClientStatus.SUCCESS;
            case NotEncrypt:
                logger.info(Common.addTag("[Encrypt] haven't mask model"));
                return FLClientStatus.SUCCESS;
            default:
                logger.severe(Common.addTag("[Encrypt] The encrypt level is error, not encrypt by default"));
                return FLClientStatus.SUCCESS;
        }
    }


    public FLClientStatus testCombineModel() {
        status = FLClientStatus.SUCCESS;
        retcode = ResponseCode.SUCCEED;
        logger.info(Common.addTag("===================================test combine model from server==================================="));
        if (flParameter.getFlName().equals("adbert")) {
            AdInferBert adInferBert = AdInferBert.getInstance();
            int dataSize = adInferBert.initDataSet( flParameter.getTestDataset(), flParameter.getVocabFile(), flParameter.getIdsFile(), true);
            if (dataSize <= 0) {
                logger.severe(Common.addTag("[evaluate] unsolved error code in <adTrainBert.initDataSet>: the return dataSize<=0"));
                status = FLClientStatus.FAILED;
                retcode = ResponseCode.RequestError;
                return status;
            }
            float acc = adInferBert.evalModel();
            if (acc == Float.NaN) {
                logger.severe(Common.addTag("[evaluate] unsolved error code in <adTrainBert.evalModel>: the return acc is NAN"));
                status = FLClientStatus.FAILED;
                retcode = ResponseCode.RequestError;
                return status;
            }
            logger.info(Common.addTag("[evaluate] modelPath: " + flParameter.getInferModelPath() + " dataPath: " + flParameter.getTestDataset() + " vocabFile: " + flParameter.getVocabFile() + " idsFile: " + flParameter.getIdsFile()));
            logger.info(Common.addTag("[evaluate] evaluate acc: " + acc));
        } else if (flParameter.getFlName().equals("lenet")) {
            TrainLenet trainLenet = TrainLenet.getInstance();
            int dataSize = trainLenet.initDataSet(flParameter.getTestDataset().split(",")[0], flParameter.getTestDataset().split(",")[1]);
            if (dataSize <= 0) {
                logger.severe(Common.addTag("[evaluate] unsolved error code in <trainLenet.initDataSet>: the return dataSize<=0"));
                status = FLClientStatus.FAILED;
                retcode = ResponseCode.RequestError;
                return status;
            }
            float acc = trainLenet.evalModel();
            if (acc == Float.NaN) {
                logger.severe(Common.addTag("[evaluate] unsolved error code in <trainLenet.evalModel>: the return acc is NAN"));
                status = FLClientStatus.FAILED;
                retcode = ResponseCode.RequestError;
                return status;
            }
            logger.info(Common.addTag("[evaluate] modelPath: " + flParameter.getInferModelPath() + " dataPath: " + flParameter.getTestDataset().split(",")[0] + " labelPath: " + flParameter.getTestDataset().split(",")[1]));
            logger.info(Common.addTag("[evaluate] evaluate acc: " + acc));
        }
        return status;
    }



    /**
     * @param dataPath,  train or test dataset and label set
     */
    public int setInput(String dataPath) {
        retcode = ResponseCode.SUCCEED;
        logger.info(Common.addTag("==========set input==========="));
        int dataSize = 0;
        if (flParameter.getFlName().equals("adbert")) {
            AdTrainBert adTrainBert = AdTrainBert.getInstance();
            dataSize = adTrainBert.initDataSet(dataPath, flParameter.getVocabFile(), flParameter.getIdsFile());
            logger.info(Common.addTag("[set input] " + "dataPath: " + dataPath+ " dataSize: " +  + dataSize + " vocabFile: " + flParameter.getVocabFile() + " idsFile: " + flParameter.getIdsFile()));
        } else if (flParameter.getFlName().equals("lenet")) {
            TrainLenet trainLenet = TrainLenet.getInstance();
            dataSize = trainLenet.initDataSet(dataPath.split(",")[0], dataPath.split(",")[1]);
            logger.info(Common.addTag("[set input] " + "dataPath: " + dataPath.split(",")[0]+ " dataSize: " +  + dataSize + " labelPath: " + dataPath.split(",")[1]));
        }
        if (dataSize<=0){
            retcode = ResponseCode.RequestError;
            return -1;
        }
        return dataSize;
    }

    public FLClientStatus initSession() {
        int tag = 0;
        retcode = ResponseCode.SUCCEED;
        if (flParameter.getFlName().equals("adbert")) {
            logger.info(Common.addTag("==========Loading train model, " + flParameter.getTrainModelPath() + " Create Train Session============="));
            AdTrainBert adTrainBert = AdTrainBert.getInstance();
            try {
                tag = adTrainBert.initSessionAndInputs(flParameter.getTrainModelPath(), true);
            } catch (Exception e) {
                logger.severe(Common.addTag("[initSession] Loading train ModelFile error: catch Exception: " + e.getMessage()));
                retcode = ResponseCode.RequestError;
            }

            logger.info(Common.addTag("==========Loading inference model, " + flParameter.getInferModelPath() + " Create inference Session============="));
            AdInferBert adInferBert = AdInferBert.getInstance();
            try {
                tag = adInferBert.initSessionAndInputs(flParameter.getInferModelPath(), false);
            } catch (Exception e) {
                logger.severe(Common.addTag("[initSession] Loading inference ModelFile error: catch Exception: " + e.getMessage()));
                retcode = ResponseCode.RequestError;
            }
        } else if (flParameter.getFlName().equals("lenet")) {
            logger.info(Common.addTag("==========Loading train model, " + flParameter.getTrainModelPath() + " Create Train Session============="));
            TrainLenet trainLenet = TrainLenet.getInstance();
            try {
                tag = trainLenet.initSessionAndInputs(flParameter.getTrainModelPath(), true);
            } catch (Exception e) {
                e.printStackTrace();
                logger.severe(Common.addTag("[initSession] Loading train ModelFile error: catch Exception: " + e.getMessage()));
                retcode = ResponseCode.RequestError;
            }
        }
        if (tag == -1) {
            logger.severe(Common.addTag("[initSession] unsolved error code in <initSessionAndInputs>: the return is -1"));
            retcode = ResponseCode.RequestError;
            return FLClientStatus.FAILED;
        }
        return FLClientStatus.SUCCESS;
    }

    @Override
    protected void finalize() {
        if (flParameter.getFlName().equals("adbert")) {
            logger.info(Common.addTag("===========free train session============="));
            AdTrainBert adTrainBert = AdTrainBert.getInstance();
            SessionUtil.free(adTrainBert.getTrainSession());
            if (!flParameter.getTestDataset().equals("null")) {
                logger.info(Common.addTag("===========free inference session============="));
                AdInferBert adInferBert = AdInferBert.getInstance();
                SessionUtil.free(adInferBert.getTrainSession());
            }
        } else if (flParameter.getFlName().equals("lenet")) {
            logger.info(Common.addTag("===========free session============="));
            TrainLenet trainLenet = TrainLenet.getInstance();
            SessionUtil.free(trainLenet.getTrainSession());
        }
    }

}
