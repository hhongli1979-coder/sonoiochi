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

public class FLLiteClient {
    private FLCommunication flCommunication;

    private FLClientStatus status;

    private static int iteration = 0;

    private int dataSize;
    private int iterations;
    private int epochs;
    private int batchSize;
    private int minSecretNum;
    private byte[] prime;
    private int featureSize;
    private double dp_eps = 100;
    private double dp_delta = 0.01;
    private double dp_norm_clip = 2.0;

    private String fl_name;
    private String fl_id;
    private String ip;
    private int port;
    private boolean ifAsync;
    private EncryptLevel encryptLevel;
    private boolean use_elb;
    private int serverNum;
    private int train_batch_num;
    private String test_dataset;
    private int test_batch_num;

    private SecureProtocol secureProtocol = new SecureProtocol();
    private static Map<String, float[]> mapBeforeTrain;


    public FLLiteClient(String ip, int port, String fl_name, String fl_id, boolean ifAsync, EncryptLevel encryptLevel, boolean use_elb, int serverNum, int train_batch_num, String test_dataset, int test_batch_num, int dataSize) {
        flCommunication = FLCommunication.getInstance();
        try {
            flCommunication.setTimeOut(100);
        } catch (TimeoutException e) {
            e.printStackTrace();
        }
        this.ip = ip;
        this.port = port;
        this.fl_name = fl_name;
        this.fl_id = fl_id;
        this.ifAsync = ifAsync;
        this.encryptLevel = encryptLevel;
        this.use_elb = use_elb;
        this.serverNum = serverNum;
        this.train_batch_num = train_batch_num;
        this.test_dataset = test_dataset;
        this.test_batch_num = test_batch_num;
        this.dataSize = dataSize;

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

    public FLClientStatus checkStatus() {
        return this.status;
    }

    public void syncFLJob(int epoch, int batch_num) {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        // 1. verify server
        {
            System.out.println("[startFLJob] ========Verify server========");
            StartFLJob startFLJob = StartFLJob.getInstance();
            byte[] msg = startFLJob.getRequestStartFLJob(fl_name, fl_id, 100,iteration);
            byte[] message = new byte[0];
            try {
                message = flCommunication.syncRequest(url + "/startFLJob", msg);
            } catch (IOException e) {
                e.printStackTrace();
            }
            ByteBuffer buffer = ByteBuffer.wrap(message);
            ResponseFLJob flJob = ResponseFLJob.getRootAsResponseFLJob(buffer);
            iteration = flJob.iteration();
            FLClientStatus status = startFLJob.doResponse(fl_name,flJob);
            if (status != FLClientStatus.SUCCESS) {
                throw new RuntimeException();
            }
        }

        // 2. update model, and push features map to server
        {
            System.out.println("[Train] ===========Training===========");
            Train train = Train.getInstance();
            train.train(epoch, batch_num);
            UpdateModel updateModel = UpdateModel.getInstance();
            byte[] updateModelBuffer = updateModel.getRequestUpdateFLJob(encryptLevel, fl_name, fl_id, iteration, secureProtocol);
            byte[] message = new byte[0];
            try {
                message = flCommunication.syncRequest(url + "/updateModel", updateModelBuffer);
            } catch (IOException e) {
                e.printStackTrace();
            }
            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseUpdateModel response = ResponseUpdateModel.getRootAsResponseUpdateModel(debugBuffer);
            FLClientStatus status = updateModel.doResponse(response);
            if (status != FLClientStatus.SUCCESS) {
                throw new RuntimeException();
            }
        }

        // 3. update featuresMap
        {
            System.out.println("[getModel] ===========getModel=============");
            GetModel getModel = GetModel.getInstance();
            byte[] buffer = getModel.getRequestGetModel(fl_name, iterations);
            byte[] message = new byte[0];
            try {
                message = flCommunication.syncRequest(url + "/getModel", buffer);
            } catch (IOException e) {
                e.printStackTrace();
            }
            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseGetModel rgm = ResponseGetModel.getRootAsResponseGetModel(debugBuffer);
            FLClientStatus status = getModel.doResponse(fl_name,rgm);
            if (status != FLClientStatus.SUCCESS) {
                throw new RuntimeException();
            }
        }
    }



    public FLClientStatus startFLJob() {
        System.out.println("[startFLJob] ====================================Verify server====================================");
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        StartFLJob startFLJob = StartFLJob.getInstance();
        byte[] msg = startFLJob.getRequestStartFLJob(fl_name, fl_id, dataSize, iteration);
        if (ifAsync) {
            try {
                flCommunication.asyncRequest(url + "/startFLJob", msg, new IAsyncCallBack() {

                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer buffer = ByteBuffer.wrap(msg);
                        ResponseFLJob responseDataBuf = ResponseFLJob.getRootAsResponseFLJob(buffer);
                        status = judgeStartFLJob(startFLJob, responseDataBuf);
                        return status;
                    }

                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }
                });
            } catch (Exception e) {
                e.printStackTrace();
            }
        } else {
            try {
                byte[] message = flCommunication.syncRequest(url + "/startFLJob", msg);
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
        return FLClientStatus.SUCCESS;
    }

    public FLClientStatus judgeStartFLJob(StartFLJob startFLJob, ResponseFLJob responseDataBuf) {
        iteration = responseDataBuf.iteration();
        FLClientStatus response = startFLJob.doResponse(fl_name,responseDataBuf);
        switch (response) {
            case SUCCESS:
                System.out.println("[startFLJob] startFLJob success");
                featureSize = startFLJob.getFeatureSize();    // todo get feature size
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
            train.train(fl_name, train_batch_num, epochs * train_batch_num);
            return FLClientStatus.SUCCESS;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("[train] unsolved error code in localTrain");
            return FLClientStatus.FAILED;
        }
    }

    public FLClientStatus updateModel() {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[updateModel] ==============updateModel url: " + url + "==============");
        UpdateModel updateModelBuf = UpdateModel.getInstance();
        byte[] updateModelBuffer = updateModelBuf.getRequestUpdateFLJob(encryptLevel, fl_name, fl_id, iteration, secureProtocol);
        if (ifAsync) {
            try {
                flCommunication.asyncRequest(url + "/updateModel", updateModelBuffer, new IAsyncCallBack() {
                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer debugBuffer = ByteBuffer.wrap(msg);
                        ResponseUpdateModel responseDataBuf = ResponseUpdateModel.getRootAsResponseUpdateModel(debugBuffer);
                        status = updateModelBuf.doResponse(responseDataBuf);
                        return status;
                    }

                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }
                });
            } catch (Exception e) {
                e.printStackTrace();
            }
        } else {
            try {
                byte[] message = flCommunication.syncRequest(url + "/updateModel", updateModelBuffer);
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
        return FLClientStatus.SUCCESS;
    }


    public FLClientStatus getModel() {
        String url = Common.generateUrl(use_elb, ip, port, serverNum);
        System.out.println("[getModel] ===========getModel url: " + url + "==============");
        GetModel getModelBuf = GetModel.getInstance();
        byte[] buffer = getModelBuf.getRequestGetModel(fl_name, iteration);
        if (ifAsync) {
            try {

                flCommunication.asyncRequest(url + "/getModel", buffer, new IAsyncCallBack() {
                    @Override
                    public FLClientStatus onResponse(byte[] msg) {
                        ByteBuffer debugBuffer = ByteBuffer.wrap(msg);
                        ResponseGetModel rgm = ResponseGetModel.getRootAsResponseGetModel(debugBuffer);
                        status = getModelBuf.doResponse(fl_name, rgm);
                        return status;
                    }

                    @Override
                    public FLClientStatus onFailure(IOException exception) {
                        exception.printStackTrace();
                        return FLClientStatus.FAILED;
                    }
                });
            } catch (Exception e) {
                e.printStackTrace();
                return FLClientStatus.FAILED;
            }
        } else {
            try {
                byte[] message = flCommunication.syncRequest(url + "/getModel", buffer);
                System.out.println("[getModel] get model request success");
                ByteBuffer debugBuffer = ByteBuffer.wrap(message);
                ResponseGetModel responseDataBuf = ResponseGetModel.getRootAsResponseGetModel(debugBuffer);
                status = getModelBuf.doResponse(fl_name,responseDataBuf);
                return status;
            } catch (IOException e) {
                System.out.println("[getModel] un sloved error code");
                e.printStackTrace();
                status = FLClientStatus.FAILED;
                return FLClientStatus.FAILED;
            }

        }
        return FLClientStatus.SUCCESS;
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
        switch (encryptLevel) {
            case PWEncrypt:
                System.out.println("[Encrypt] creating feature mask of <" + encryptLevel.toString() + ">");
                secureProtocol.setPWParameter(fl_id, iteration, ip, port, minSecretNum, prime, featureSize, ifAsync, use_elb, serverNum);
                curStatus = secureProtocol.pwCreateMask();
                System.out.println("[Encrypt] the response of create mask for <" + encryptLevel.toString() + "> : " + curStatus);
                return curStatus;
            case DPEncrypt:
                // TODO jxl set parameters
                LiteTrain liteTrain = LiteTrain.getInstance();
                Map<String, float[]> map = liteTrain.getFeaturesMap(fl_name);
                Map<String, float[]> copyMap = getOldMapCopy(map);
                curStatus = secureProtocol.setDPParameter(fl_id, iteration, ip, port, ifAsync, use_elb, serverNum, dp_eps, dp_delta, dp_norm_clip, copyMap);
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
        switch (encryptLevel) {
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

    public FLClientStatus testCombineModel() {
        System.out.println("===================================test combine model from server===================================");
        try {
            setInput(test_dataset, test_batch_num);
            evaluate();
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("[test] unsolved error code in test");
            return FLClientStatus.FAILED;
        }
        return FLClientStatus.SUCCESS;
    }


    /**
     * init runtime resource only needs to be called once per client
     */
    public void initRuntimeResource() {
//        Train train = Train.getInstance();
//        train.prepare();
    }

    /**
     * @param dataset,  train or test dataset and label set
     * @param batch_num
     */
    public void setInput(String dataset, int batch_num) {
        System.out.println("==========set input===========");
        System.out.println("[set input] " + "data_path: " + dataset + " batch_num: " + batch_num);
        LiteTrain train = LiteTrain.getInstance();
        train.setInput(dataset, batch_num);
    }

    /**
     * evalute trained model performance
     */
    public void evaluate() {
        System.out.println("===========evaluate=============");
        try {
            LiteTrain train = LiteTrain.getInstance();
            float status = train.inference(fl_name, test_batch_num);}
        catch (Exception e) {
            System.out.println("inference failed");
            throw new RuntimeException();
        }
    }

    @Override
    protected void finalize() {
        LiteTrain train = LiteTrain.getInstance();
        train.free();
    }
}
