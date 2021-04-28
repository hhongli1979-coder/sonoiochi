package com.huawei.flclient;

import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;

import static com.huawei.flclient.FLParameter.SLEEP_TIME;

public class SyncFLJob {
    private FLParameter flParameter = FLParameter.getInstance();

    public void flJObRun() {
        FLLiteClient client = new FLLiteClient();
        client.initRuntimeResource();

        FLClientStatus curStatus;
        do {
            System.out.println("request flID: " + flParameter.getFlID());
            int trainDataSize = client.setInput(flParameter.getTrainDataset());
            if (flParameter.getFlName().equals("lenet"))
                trainDataSize = trainDataSize / (32*32*3*4);
            System.out.println("train path: " + flParameter.getTrainDataset());
            System.out.println("train data size: " + trainDataSize);
            client.setTrainDataSize(trainDataSize);

            // startFLJob
            {
                curStatus = client.startFLJob();
                if (curStatus == FLClientStatus.RESTRAT) {
                    waitSomeTime();
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[startFLJob] startFLJob failed");
                    System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[startFLJob] startFLJob succeed");
                System.out.println("[startFLJob] iterations: " + client.getIterations());
                System.out.println("[startFLJob] epochs: " + client.getEpochs());
                System.out.println("[startFLJob] batchSize: " + client.getBatchSize());
                System.out.println("[startFLJob] curIteration: " + client.getIteration());
            }

            // todo zs : need add: Synchronously start the <create mask> and <train>.

            // create mask
            curStatus = client.getFeatureMask();
            if (curStatus == FLClientStatus.RESTRAT) {
                waitSomeTime();
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[Encrypt] create mask failed");
                System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                break;
            }

            // train
            curStatus = client.localTrain();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[train] train failed");
                System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[train] train succeed");

            // updateModel
            curStatus = client.updateModel();
            if (curStatus == FLClientStatus.RESTRAT) {
                waitSomeTime();
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[updateModel] updateModel failed");
                System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[updateModel] updateModel succeed");

            // unmasking
            curStatus = client.unMasking();
            if (curStatus == FLClientStatus.RESTRAT) {
                waitSomeTime();
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[Encrypt] unmasking failed");
                System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                break;
            }


            // getModel
            curStatus = client.getModel();
            while (curStatus == FLClientStatus.WAIT) {
                waitSomeTime();
                curStatus = client.getModel();
            }
            if (curStatus == FLClientStatus.RESTRAT) {
                waitSomeTime();
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[getModel] getModel failed");
                System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[getModel] getModel succeed");


            //test combine model from server
            if (flParameter.getTestDataset().equals("null")){
                System.out.println("[test] the testDataset is null, don't evaluate the combine model");
            } else {
                curStatus = client.testCombineModel();
                if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[test] test failed");
                    System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[test] test succeed");
            }
            System.out.println("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================");

        } while (client.getIteration() < client.getIterations());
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

    public void waitSomeTime() {
        if (flParameter.getSleepTime() != 0)
            sleep(flParameter.getSleepTime());
        else
            sleep(SLEEP_TIME);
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

    public int modelInferenceSingleDataFromBuffer(String data, ByteBuffer modelPath, String[] vocal_file, int numThreads, int topK) {
        LiteTrain train = LiteTrain.getInstance();
        System.out.println("==========initial model===========");
        train.initFromBuffer(modelPath, numThreads);
        System.out.println("data: " + data);
        System.out.println("===========model inference=============");
        try {
            int labels = train.getInferLabelFromVocab(data, vocal_file, topK);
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


    public static void main(String[] args) {  // todo for test
        String trainDataset = args[0];
        String testDataset = args[1];
        String flName = args[2];
        String modelPath = args[3];
        String flID = args[4];
        String ip = args[5];
        boolean ssl = Boolean.parseBoolean(args[6]);
        int port = Integer.parseInt(args[7]);
        String encryptLevel = args[8];
        String earlyStopMod = args[9];
        boolean useElb = Boolean.parseBoolean(args[10]);
        int serverNum = Integer.parseInt(args[11]);
        String task = args[12];
        System.out.println("task: " + task);
        String vocabFile = trainDataset.split(",")[1];

        // todo test
        System.out.println("[args] trainDataset: " + trainDataset);
        System.out.println("[args] testDataset: " + testDataset);
        System.out.println("[args] flName: " + flName);
        System.out.println("[args] modelPath: " + modelPath);
        System.out.println("[args] flID: " + flID);
        System.out.println("[args] ip: " + ip);
        System.out.println("[args] ssl: " + ssl);
        System.out.println("[args] port: " + port);
        System.out.println("[args] encryptLevel: " + encryptLevel);
        System.out.println("[args] earlyStopMod: " + earlyStopMod);
        System.out.println("[args] task: " + task);
        System.out.println("[args] useElb: " + useElb);
        System.out.println("[args] serverNum: " + serverNum);
        System.out.println("[args] task: " + task);

        SyncFLJob syncFLJob = new SyncFLJob();
        if (task.equals("train")) {
            FLParameter flParameter = FLParameter.getInstance();
            flParameter.setTrainDataset(trainDataset);
            flParameter.setTestDataset(testDataset);
            flParameter.setFlName(flName);
            flParameter.setModelPath(modelPath);
            flParameter.setFlID(flID);
            flParameter.setIp(ip);
            flParameter.setSsl(ssl);
            flParameter.setPort(port);
            flParameter.setEncryptLevel(encryptLevel);
            flParameter.setEarlyStopMod(earlyStopMod);
            flParameter.setUseElb(useElb);
            flParameter.setServerNum(serverNum);
            syncFLJob.flJObRun();                                                  // for train in lite
        } else if (task.equals("inference")) {
            syncFLJob.modelInference(testDataset, modelPath);        // for inference in lite
        } else {
            String[] vocal = {"hello1", "hello2"};
            ByteBuffer modelPathBuf = syncFLJob.loadModelFile(modelPath);
            syncFLJob.modelInferenceSingleDataFromBuffer("push", modelPathBuf, vocal, 1, 3);
        }

    }
}
