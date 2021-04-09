package com.huawei.flclient;

import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;

public class AsyncFLJob {
    public AsyncFLJob() {}

    public void asyncFLJobRun(String url, String flName, String modelPath, String flID, int batchSize, int epochs, int iterations, String trainDataset, String testDataset, EarlyStopMod earlyStopMod, boolean ifInteract) {
        AsyncFLClient client = new AsyncFLClient(url, flName, modelPath, flID, batchSize, epochs, testDataset, earlyStopMod);
        client.initRuntimeResource();
        int curIter = 0;
        FLClientStatus curStatus;
        do {
            curIter += 1;
            System.out.println("request flID: " + flID);
            // asyncGetModel
            if (ifInteract) {
                curStatus = client.requestAsyncGetModel();
                if (curStatus == FLClientStatus.RESTRAT) {
                    sleep(300);
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[AsyncGetModel] AsyncGetModel failed");
                    System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[AsyncGetModel] AsyncGetModel succeed");
            }


            //test combine model from server
            if (testDataset.equals("null")){
                System.out.println("[test] the testDataset is null, don't evaluate the combine model");
            } else {
                curStatus = client.testCombineModel();
                if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[test] test failed");
                    System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[test] test succeed");
            }

            // local train
            System.out.println("[train] ========================================================global train epoch " + curIter + "========================================================");
            int trainDataSize = client.setInput(trainDataset);
            if (flName.equals("lenet")) {
                trainDataSize = trainDataSize / (32*32*3*4);
            }
            client.setTrainDataSize(trainDataSize);
            curStatus = client.localTrain();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[train] train failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[train] train succeed");

            // asyncUpdateModel
            if (ifInteract) {
                curStatus = client.requestAsyncUpdateModel();
                if (curStatus == FLClientStatus.RESTRAT) {
                    sleep(300);
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[asyncUpdateModel] asyncUpdateModel failed");
                    System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[asyncUpdateModel] asyncUpdateModel succeed");
            }
            System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");

        } while (curIter < iterations);
        client.finalize();
        System.out.println("train finish");
    }

    public void sleep(long millis) {
        try {
            Thread.sleep(millis);                 //1000 milliseconds is one second.
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    public int[] modelInference(String dataPath, String modelPath) {
        LiteTrain train = LiteTrain.getInstance();
        System.out.println("==========initial model===========");
        train.init(modelPath);
        System.out.println("==========set input===========");
        int dataSize = train.setInput(dataPath);
        System.out.println("[set input] " + "dataPath: " + dataPath + " dataSize: " + dataSize);
        System.out.println("===========model inference=============");
        try {
            int[] labels = train.getInferLabels();
            System.out.println("[model inference] the predicted labels: ");
            for (int i = 0; i < labels.length; i++) {
                System.out.print(labels[i] + " ");
            }
            System.out.println();
            train.free();
            System.out.println("inference finish");
            return labels;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("inference failed");
            throw new RuntimeException();
        }
    }

    public int modelInferenceSingleData(String data, String modelPath, String vocal_file) {
        LiteTrain train = LiteTrain.getInstance();
        System.out.println("==========initial model===========");
        train.init(modelPath);
        System.out.println("data: " + data);
        System.out.println("===========model inference=============");
        try {
            int labels = train.getInferLabel(data, vocal_file);
            System.out.println("[model inference] the predicted labels: " + labels);
            train.free();
            System.out.println("inference finish");
            return labels;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("inference failed");
            throw new RuntimeException();
        }
    }

    public int modelInferenceSingleDataFromBuffer(String data, ByteBuffer modelPath, String[] vocal_file, int numThreads) {
        LiteTrain train = LiteTrain.getInstance();
        System.out.println("==========initial model===========");
        train.initFromBuffer(modelPath, numThreads);
        System.out.println("data: " + data);
        System.out.println("===========model inference=============");
        try {
            int labels = train.getInferLabelFromVocab(data, vocal_file);
            System.out.println("[model inference] the predicted labels: " + labels);
            train.free();
            System.out.println("inference finish");
            return labels;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("inference failed");
            throw new RuntimeException();
        }
    }

    public ByteBuffer loadModelFile(String modelPath) {
        InputStream input = null;
        try {
            input = new FileInputStream(modelPath);
            byte[] bytes = new byte[input.available()];
            input.read(bytes);
            return ByteBuffer.allocateDirect(bytes.length).put(bytes);
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("loadModelFile error");
        }
        return null;
    }

    public static void main(String[] args) {
        String url = args[0];
        String flName = args[1];
        String modelPath = args[2];
        String flID = args[3];
        int batchSize = Integer.parseInt(args[4]);
        int epochs = Integer.parseInt(args[5]);
        int iterations = Integer.parseInt(args[6]);
        String trainDataset = args[7];
        String testDataset = args[8];
        EarlyStopMod earlyStopMod = EarlyStopMod.valueOf(args[9]);
        String task = args[10];
        boolean ifInteract = Boolean.parseBoolean(args[11]);

        // todo test
        System.out.println("[args] url: " + url);
        System.out.println("[args] flName: " + flName);
        System.out.println("[args] modelPath: " + modelPath);
        System.out.println("[args] flID: " + flID);
        System.out.println("[args] batchSize: " + batchSize);
        System.out.println("[args] epochs: " + epochs);
        System.out.println("[args] iterations: " + iterations);
        System.out.println("[args] trainDataset: " + trainDataset);
        System.out.println("[args] testDataset: " + testDataset);
        System.out.println("[args] earlyStopMod: " + earlyStopMod);
        System.out.println("[args] task: " + task);
        System.out.println("[args] ifInteract: " + ifInteract);
        AsyncFLJob asyncFLJob = new AsyncFLJob();
        if (task.equals("train")) {
            asyncFLJob.asyncFLJobRun(url, flName, modelPath, flID, batchSize, epochs, iterations, trainDataset, testDataset, earlyStopMod, ifInteract);
        } else if (task.equals("inference")) {
            asyncFLJob.modelInference(trainDataset, modelPath);
        } else {
            String[] vocal = {"hello1", "hello2"};
            ByteBuffer modelPathBuf = asyncFLJob.loadModelFile(modelPath);
            asyncFLJob.modelInferenceSingleDataFromBuffer("hello", modelPathBuf, vocal, 1);
        }
      

    }
}
