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
import mindspore.schema.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Date;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.TimeoutException;
import static com.huawei.flclient.FLParameter.TIME_OUT;

public class FLLiteClient {
    private FLCommunication flCommunication;

    private FLClientStatus status;

    private static int iteration = 0;
    private int iterations;
    private int epochs;
    private int batchSize;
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


    public FLLiteClient() {
        flCommunication = FLCommunication.getInstance();
        try {
            if (flParameter.getTimeOut() != 0)
                flCommunication.setTimeOut(flParameter.getTimeOut());
            else
                flCommunication.setTimeOut(TIME_OUT);
        } catch (TimeoutException e) {
            e.printStackTrace();
        }
    }

    public void setGlobalParameters(ResponseFLJob flJob) {
        FLPlan flPlan = flJob.flPlanConfig();
        if (flPlan != null) {
            iterations = flPlan.iterations();
            epochs = flPlan.epochs();
            batchSize = flPlan.miniBatch();
//            minSecretNum = 3;
//            String prime_s = "238586b57e1179feb154e90ace3e1886a36714ca789702ba31fda502b2c4eab4c7";
//            byte[] prime_b = BaseUtil.hexString2ByteArray(prime_s);
//            prime = prime_b;
            CipherPublicParams cipherPublicParams = flPlan.cipher();
            minSecretNum = cipherPublicParams.t();
            int primeLength = cipherPublicParams.primeLength();
            prime = new byte[primeLength];
            for (int i = 0; i < primeLength; i++) {
                prime[i] = (byte) cipherPublicParams.prime(i);
            }
            dpEps = cipherPublicParams.dpEps();
            dpDelta = cipherPublicParams.dpDelta();
            dpNormClip = cipherPublicParams.dpNormClip();
            String encrypt_level = cipherPublicParams.encryptType();
            flParameter.setEncryptLevel(encrypt_level);
            System.out.println("[Encrypt] the minSecretNum from server: " + minSecretNum);
            System.out.println("[Encrypt] the prime from server: " + BaseUtil.byte2HexString(prime));
        } else {  //todo for test
            iterations = 5;
            epochs = 20;
            batchSize = 32;
            minSecretNum = 3;
            String prime_s = "238586b57e1179feb154e90ace3e1886a36714ca789702ba31fda502b2c4eab4c7";
            byte[] prime_b = BaseUtil.hexString2ByteArray(prime_s);
            prime = prime_b;
            featureSize = 66404;
        }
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

    public void setTrainDataSize(int trainDataSize) {
        this.trainDataSize = trainDataSize;
    }

    public FLClientStatus checkStatus() {
        return this.status;
    }



    public FLClientStatus startFLJob() {
        System.out.println("[startFLJob] ====================================Verify server====================================");
        String url = Common.generateUrl(flParameter.isUseElb(), flParameter.getIp(), flParameter.getPort(), flParameter.getServerNum());
        StartFLJob startFLJob = StartFLJob.getInstance();
        byte[] msg = startFLJob.getRequestStartFLJob(trainDataSize, iteration);
        try {
            // todo test
            long start = startTime("single startFLJob");

            byte[] message = flCommunication.syncRequest(url + "/startFLJob", msg);

            // todo test
            endTime(start, "single startFLJob");

            ByteBuffer buffer = ByteBuffer.wrap(message);
            ResponseFLJob responseDataBuf = ResponseFLJob.getRootAsResponseFLJob(buffer);
            status = judgeStartFLJob(startFLJob, responseDataBuf);
            return status;

        } catch (IOException e) {
            System.out.println("[startFLJob] un sloved error code in StartFLJob");
            e.printStackTrace();
            status = FLClientStatus.FAILED;
            return status;
        }

    }

    public FLClientStatus judgeStartFLJob(StartFLJob startFLJob, ResponseFLJob responseDataBuf) {
        iteration = responseDataBuf.iteration();
        FLClientStatus response = startFLJob.doResponse(responseDataBuf);
        switch (response) {
            case SUCCESS:
                System.out.println("[startFLJob] startFLJob success");
                featureSize = startFLJob.getFeatureSize();
                secureProtocol.setEncryptFeatureName(startFLJob.getEncryptFeatureName());
                System.out.println("[startFLJob] ***the feature size get in ResponseFLJob***: " + featureSize);
                setGlobalParameters(responseDataBuf);
                break;
            case RESTRAT:
                System.out.println("[startFLJob] out of time: need wait and request startFLJob again");
//                long waitTime = getWaitTime(responseDataBuf.nextReqTime());
//                sleep(waitTime);
                break;
            case FAILED:
                System.out.println("[startFLJob] startFLJob failed");
                break;
            default:
                System.out.println("[startFLJob] failed: the response of startFLJob is out of range <SUCCESS，WAIT，FAILED，Restart>");
        }
        return response;
    }



    public FLClientStatus localTrain() {
        System.out.println("[train] ========================================================global train epoch " + iteration + "========================================================");
        try {
            LiteTrain train = LiteTrain.getInstance();
            train.train(batchSize, epochs, flParameter.getEarlyStopMod().ordinal());
            return FLClientStatus.SUCCESS;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("[train] unsolved error code in localTrain");
            return FLClientStatus.FAILED;
        }
    }

    public FLClientStatus updateModel() {
        String url = Common.generateUrl(flParameter.isUseElb(), flParameter.getIp(), flParameter.getPort(), flParameter.getServerNum());
        System.out.println("[updateModel] ==============updateModel url: " + url + "==============");
        UpdateModel updateModelBuf = UpdateModel.getInstance();
        byte[] updateModelBuffer = updateModelBuf.getRequestUpdateFLJob(iteration, secureProtocol, trainDataSize);
        try {
            // todo test
            long start = startTime("single updateModel");

            byte[] message = flCommunication.syncRequest(url + "/updateModel", updateModelBuffer);

            // todo test
            endTime(start, "single updateModel");

            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseUpdateModel responseDataBuf = ResponseUpdateModel.getRootAsResponseUpdateModel(debugBuffer);
            status = updateModelBuf.doResponse(responseDataBuf);
            System.out.println("[updateModel] get response from server ok!");
            return status;
        } catch (IOException e) {
            System.out.println("[updateModel] unsolved error code in updateModel");
            e.printStackTrace();
            status = FLClientStatus.FAILED;
            return status;
        }
    }


    public FLClientStatus getModel() {
        String url = Common.generateUrl(flParameter.isUseElb(), flParameter.getIp(), flParameter.getPort(), flParameter.getServerNum());
        System.out.println("[getModel] ===========getModel url: " + url + "==============");
        GetModel getModelBuf = GetModel.getInstance();
        byte[] buffer = getModelBuf.getRequestGetModel(flParameter.getFlName(), iteration);
        try {
            // todo test
            long start = startTime("single getModel");

            byte[] message = flCommunication.syncRequest(url + "/getModel", buffer);

            // todo test
            endTime(start, "single getModel");

            System.out.println("[getModel] get model request success");
            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseGetModel responseDataBuf = ResponseGetModel.getRootAsResponseGetModel(debugBuffer);
            status = getModelBuf.doResponse(responseDataBuf);
            return status;
        } catch (IOException e) {
            System.out.println("[getModel] un sloved error code");
            e.printStackTrace();
            status = FLClientStatus.FAILED;
            return FLClientStatus.FAILED;
        }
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
                System.out.println("[Encrypt] creating feature mask of <" + flParameter.getEncryptLevel().toString() + ">");
                secureProtocol.setPWParameter(iteration, minSecretNum, prime, featureSize);
                curStatus = secureProtocol.pwCreateMask();
                System.out.println("[Encrypt] the response of create mask for <" + flParameter.getEncryptLevel().toString() + "> : " + curStatus);
                return curStatus;
            case DPEncrypt:
                // TODO jxl set parameters
                LiteTrain liteTrain = LiteTrain.getInstance();
                Map<String, float[]> map = liteTrain.getFeaturesMap();
                Map<String, float[]> copyMap = getOldMapCopy(map);
                curStatus = secureProtocol.setDPParameter(iteration, dpEps, dpDelta, dpNormClip, copyMap);
                if (curStatus != FLClientStatus.SUCCESS) {
                    System.out.println("---Differential privacy init failed---");
                    return FLClientStatus.FAILED;}
                System.out.println("[Encrypt] set parameters for DPEncrypt!");
                return FLClientStatus.SUCCESS;
            case NotEncrypt:
                System.out.println("[Encrypt] don't mask model");
                return FLClientStatus.SUCCESS;
            default:
                System.out.println("[Encrypt] The encrypt level is error!");
                return FLClientStatus.SUCCESS;
        }
    }


    public FLClientStatus unMasking() {
        FLClientStatus curStatus;
        switch (flParameter.getEncryptLevel()) {
            case PWEncrypt:
                curStatus = secureProtocol.pwUnmasking();
                System.out.println("[Encrypt] the response of unmasking : "+curStatus);
                return curStatus;
            case DPEncrypt:
                System.out.println("[Encrypt] DPEncrypt do not need unmasking");
                return FLClientStatus.SUCCESS;
            case NotEncrypt:
                System.out.println("[Encrypt] haven't mask model");
                return FLClientStatus.SUCCESS;
            default:
                System.out.println("[Encrypt] The encrypt level is error!");
                return FLClientStatus.SUCCESS;
        }

//            System.out.println("unmasking OutOfTime, need wait and request again");
//            long waitTime = getWaitTime(secureProtocol.getNextRequestTime());
//            sleep(waitTime);
//            FLClientStatus curResponse = startFLJob();
//            curStatus = startUpdateModel(curResponse);
//            status = curStatus;
//            return curStatus;

    }


    public FLClientStatus testCombineModel() {
        System.out.println("===================================test combine model from server===================================");
        try {
            setInput(flParameter.getTestDataset());
            evaluate();
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("[test] unsolved error code in test");
            return FLClientStatus.FAILED;
        }
        return FLClientStatus.SUCCESS;
    }



    /**
     * initialize model
     */
    public void initRuntimeResource() {
        LiteTrain train = LiteTrain.getInstance();
        train.init(flParameter.getModelPath());
    }

    /**
     * @param dataset,  train or test dataset and label set
     */
    public int setInput(String dataset) {
        System.out.println("==========set input===========");
        LiteTrain train = LiteTrain.getInstance();
        int dataSize = train.setInput(dataset);
        System.out.println("[set input] " + "dataPath: " + dataset + " dataSize: " + dataSize);
        return dataSize;
    }

    /**
     * evaluate trained model performance
     */
    public void evaluate() {
        System.out.println("===========evaluate=============");
        try {
            LiteTrain train = LiteTrain.getInstance();
            float acc = train.infer();
            System.out.println("[test] test acc: " + acc);
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("inference failed");
            throw new RuntimeException();
        }
    }

    @Override
    protected void finalize() {
        LiteTrain train = LiteTrain.getInstance();
        train.free();
    }

    public void sleep(long millis) {
        try {
            Thread.sleep(millis);                 //1000 milliseconds is one second.
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    public long getWaitTime(String nextRequestTime) {
        Date date = new Date();
        long currentTime = date.getTime();
        long waitTime = Long.valueOf(nextRequestTime) - currentTime;
        return waitTime;
    }

    public long startTime(String tag) {
        Date startDate = new Date();
        long startTime = startDate.getTime();
        System.out.println("[debug time] " + flParameter.getFlID() + " " + iteration + " <" + tag + "> start time: "+startTime);
        return startTime;
    }

    public void endTime(long start, String tag) {
        Date endDate = new Date();
        long endTime = endDate.getTime();
        System.out.println("[debug time] " + flParameter.getFlID() + " " + iteration + " <" + tag + "> end time: "+endTime);
        System.out.println("[debug time] " + flParameter.getFlID() + " " + iteration + " <" + tag + "> interval time(ms): "+(endTime-start));

    }
}
