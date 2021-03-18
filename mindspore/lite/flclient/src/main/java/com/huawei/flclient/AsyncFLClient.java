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
    private String fl_name;
    private String fl_id;
    private int iteration = 0;
    private String  framework;
    private int trainDataSize;
    private int epochs;
    private int train_batch_num;
    private String test_dataset;
    private int test_batch_num;

    public AsyncFLClient(String url, String fl_name, String fl_id, String framework, int trainDataSize, int epochs, int train_batch_num, String test_dataset, int test_batch_num) {
        flCommunication = FLCommunication.getInstance();
        try {
            flCommunication.setTimeOut(100);
        } catch (TimeoutException e) {
            e.printStackTrace();
        }
        this.url = url;
        this.fl_name = fl_name;
        this.fl_id = fl_id;
        this.framework = framework;
        this.trainDataSize = trainDataSize;
        this.epochs = epochs;
        this.train_batch_num = train_batch_num;
        this.test_dataset = test_dataset;
        this.train_batch_num = test_batch_num;
    }

    public int getIteration() {
        return iteration;
    }

    public FLClientStatus requestAsyncUpdateModel() {
        FlatBufferBuilder builder = new FlatBufferBuilder();
        int flName = builder.createString(fl_name);
        int flID = builder.createString(fl_id);
        int fmOffset = 0;
        if (framework.equals("micro")) {
            Train train = Train.getInstance();
            int[] fmOffsets = train.getFeaturesMap(builder);
            fmOffset = RequestAsyncUpdateModel.createFeatureMapVector(builder, fmOffsets);
        } else if (framework.equals("lite")) {
            LiteTrain train = LiteTrain.getInstance();
            int[] fmOffsets = train.getFeaturesMap(fl_name, builder);
            fmOffset = RequestAsyncUpdateModel.createFeatureMapVector(builder, fmOffsets);
        }
        int requestAsyncUpdateModel = RequestAsyncUpdateModel.createRequestAsyncUpdateModel(builder, flName, flID, iteration, trainDataSize, fmOffset);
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
        int flName = builder.createString(fl_name);
        int requestAsyncGetModelRoot = RequestAsyncGetModel.createRequestAsyncGetModel(builder, flName, iteration);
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
                if (framework.equals("micro")) {
                    Train train = Train.getInstance();
                    train.updateFeatures(fms);
                } else if (framework.equals("lite")) {
                    LiteTrain train = LiteTrain.getInstance();
                    train.updateFeatures(fl_name,fms);
                }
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
        System.out.println("[train] ========================================================global train epoch " + iteration + "========================================================");
        try {
            if (framework.equals("micro")) {
                Train train = Train.getInstance();
                train.train(epochs, train_batch_num);
            } else if (framework.equals("lite")) {
                LiteTrain train = LiteTrain.getInstance();
                train.train(fl_name, train_batch_num, epochs * train_batch_num);
            }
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
        if (framework.equals("micro")) {
            Train train = Train.getInstance();
            train.prepare();
        }
    }

    /**
     * @param dataset,  train or test dataset and label set
     * @param batch_num
     */
    public void setInput(String dataset, int batch_num) {
        System.out.println("==========set input===========");
        if (framework.equals("micro")) {
            Train train = Train.getInstance();
            train.setInput(dataset, batch_num);
        } else if (framework.equals("lite")) {
            LiteTrain train = LiteTrain.getInstance();
            train.setInput(dataset, batch_num);
        }

    }

    /**
     * evalute trained model performance
     */
    public void evaluate() {
        System.out.println("===========evaluate=============");
        int status = 0;
        if (framework.equals("micro")) {
            Train train = Train.getInstance();
            status = train.inference();
        } else if (framework.equals("lite")) {
            LiteTrain train = LiteTrain.getInstance();
            status = train.inference(fl_name,32, test_batch_num);
        }
        if (status != FLClientStatus.SUCCESS.ordinal()) {
            System.out.println("inference failed");
            throw new RuntimeException();
        }
    }

    @Override
    protected void finalize() {
        if (framework.equals("micro")) {
            Train train = Train.getInstance();
            train.free();
        } else if (framework.equals("lite")) {
            LiteTrain train = LiteTrain.getInstance();
            train.free();
        }
    }
}
