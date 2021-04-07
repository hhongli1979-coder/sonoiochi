package com.huawei.flclient;

import com.google.flatbuffers.FlatBufferBuilder;
import mindspore.schema.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.concurrent.TimeoutException;

public class AsyncFLClient {
    private FLCommunication flCommunication;
    private String url;
    private String flName;
    private String modelPath;
    private String flID;
    private int batchSize;
    private int epochs;
    private String testDataset;
    private EarlyStopMod earlyStopMod;


    private int iteration = 0;
    private int trainDataSize;
    public AsyncFLClient(String url, String flName, String modelPath, String flID, int batchSize, int epochs, String testDataset, EarlyStopMod earlyStopMod) {
        flCommunication = FLCommunication.getInstance();
        try {
            flCommunication.setTimeOut(100);
        } catch (TimeoutException e) {
            e.printStackTrace();
        }
        this.url = url;
        this.flName = flName;
        this.modelPath = modelPath;
        this.flID = flID;
        this.batchSize = batchSize;
        this.epochs = epochs;
        this.testDataset = testDataset;
        this.earlyStopMod = earlyStopMod;

    }



    public int getIteration() {
        return iteration;
    }

    public void setTrainDataSize(int trainDataSize) {
        this.trainDataSize = trainDataSize;
        System.out.println("[set trainDataSize] data size: " + this.trainDataSize);
    }

    public FLClientStatus requestAsyncUpdateModel() {
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int flNameOffset = builder.createString(flName);
        int flIDOffset = builder.createString(flID);
        int fmOffset = 0;
        LiteTrain train = LiteTrain.getInstance();
        int[] fmOffsets = train.getSeralizeFeaturesMap(builder);
        fmOffset = RequestAsyncUpdateModel.createFeatureMapVector(builder, fmOffsets);

        int requestAsyncUpdateModel = RequestAsyncUpdateModel.createRequestAsyncUpdateModel(builder, flNameOffset, flIDOffset, iteration, trainDataSize, fmOffset);
        builder.finish(requestAsyncUpdateModel);
        byte[] msg = builder.sizedByteArray();
        try {
            byte[] responseData = flCommunication.syncRequest(url + "/asyncUpdateModel", msg);
            ByteBuffer buffer = ByteBuffer.wrap(responseData);
            ResponseAsyncUpdateModel responseAsyncUpdateModel = ResponseAsyncUpdateModel.getRootAsResponseAsyncUpdateModel(buffer);
            FLClientStatus status = judgeRequestAsyncUpdateModel(responseAsyncUpdateModel);
            return status;
        } catch (IOException e) {
            System.out.println("[AsyncUpdateModel] un sloved error code in requestAsyncUpdateModel");
            e.printStackTrace();
            return FLClientStatus.FAILED;
        }


    }


    public FLClientStatus judgeRequestAsyncUpdateModel(ResponseAsyncUpdateModel bufData) {
        int retcode = bufData.retcode();
        System.out.println("[AsyncUpdateModel] ==========AsyncUpdateModel content is:================");
        System.out.println("[AsyncUpdateModel] ==========retcode: " + retcode);
        System.out.println("[AsyncUpdateModel] ==========reason: " + bufData.reason());
        System.out.println("[AsyncUpdateModel] ==========iteration: " + bufData.iteration());
        switch (retcode) {
            case (ResponseCode.SUCCEED):
            case (ResponseCode.SucNotReady):
                System.out.println("[AsyncUpdateModel] updateModel success");
                return FLClientStatus.SUCCESS;
            case (ResponseCode.OutOfTime):
                System.out.println("[AsyncUpdateModel] out of time: need wait and request startFLJob again");
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                System.out.println("[AsyncUpdateModel] catch RequestError or SystemError");
                return FLClientStatus.FAILED;
            default:
                return FLClientStatus.FAILED;
        }
    }


    public FLClientStatus requestAsyncGetModel() {
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int flNameOffset = builder.createString(flName);
        int requestAsyncGetModelRoot = RequestAsyncGetModel.createRequestAsyncGetModel(builder, flNameOffset, iteration);
        builder.finish(requestAsyncGetModelRoot);
        byte[] msg = builder.sizedByteArray();
        try {
            byte[] responseData = flCommunication.syncRequest(url + "/asyncGetModel", msg);
            ByteBuffer buffer = ByteBuffer.wrap(responseData);
            ResponseAsyncGetModel responseAsyncGetModel = ResponseAsyncGetModel.getRootAsResponseAsyncGetModel(buffer);
            FLClientStatus status = judgeRequestAsyncGetModel(responseAsyncGetModel);
            return status;
        } catch (IOException e) {
            System.out.println("[startFLJob] un sloved error code in requestAsyncGetModel");
            e.printStackTrace();
            return FLClientStatus.FAILED;
        }

    }

    public FLClientStatus judgeRequestAsyncGetModel(ResponseAsyncGetModel bufData) {
        int retcode = bufData.retcode();
        System.out.println("[AsyncGetModel] ==========AsyncGetModel content is:================");
        System.out.println("[AsyncGetModel] ==========retcode: " + retcode);
        System.out.println("[AsyncGetModel] ==========reason: " + bufData.reason());
        System.out.println("[AsyncGetModel] ==========iteration: " + bufData.iteration());
        switch (retcode) {
            case (ResponseCode.SUCCEED):
                System.out.println("[AsyncGetModel] getModel success");
                iteration = bufData.iteration();
                int num = bufData.featureMapLength();
                ArrayList<FeatureMap> fms = new ArrayList<FeatureMap>();
                for (int i = 0; i < num; i++) {
                    FeatureMap feature = bufData.featureMap(i);
                    fms.add(feature);
                    System.out.println("get [" + i + "] " + feature.weightFullname() + ", elenums: " + feature.dataLength());
                }
                LiteTrain train = LiteTrain.getInstance();
                train.updateFeatures(fms);
                return FLClientStatus.SUCCESS;
            case (ResponseCode.SucNotReady):
                System.out.println("[AsyncGetModel] server is not ready now: need wait and request getModel again");
                return FLClientStatus.WAIT;
            case (ResponseCode.OutOfTime):
                System.out.println("[AsyncGetModel] out of time: need wait and request startFLJob again");
                return FLClientStatus.RESTRAT;
            case (ResponseCode.RequestError):
            case (ResponseCode.SystemError):
                System.out.println("[AsyncGetModel] catch RequestError or SystemError");
                return FLClientStatus.FAILED;
            default:
                System.out.println("[AsyncGetModel] unsolved error code");
                return FLClientStatus.FAILED;
        }
    }


    public FLClientStatus localTrain() {
        try {
            LiteTrain train = LiteTrain.getInstance();
            train.train(batchSize, epochs, earlyStopMod.ordinal());
            return FLClientStatus.SUCCESS;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("[train] unsolved error code in localTrain");
            return FLClientStatus.FAILED;
        }
    }

    public FLClientStatus testCombineModel() {
        System.out.println("===================================test combine model from server===================================");
        try {
            setInput(testDataset);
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
        train.init(modelPath);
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
     * evalute trained model performance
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
}
