package com.huawei.flclient;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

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

    public int modeTrainFromBuffer(String trainFile,String[] vocal,String modelPath,int batchSize,int epoches,EarlyStopMod earlyStopMod,int numThreads) {
        LiteTrain train = LiteTrain.getInstance();
        System.out.println("==========initial model===========");
        ByteBuffer modelBuffer = loadModelFile(modelPath);
        train.initFromBuffer(modelBuffer, numThreads);
        System.out.println("trainFilePath: " + trainFile);
        System.out.println("===========model train=============");
        try {
            int trainSize = train.setAlbertInput(trainFile,vocal);
            int status = train.trainAlbert(batchSize, epoches,earlyStopMod.ordinal());
            // update modelBuffer to msfile
            updateModelFile(modelPath,modelBuffer);
            train.free();
            System.out.println("train finish");
            return status;
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("train failed");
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

    public static ByteBuffer loadModelFile(String modelPath) {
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

    public String[] fileToList(String vocabFile) {
        Path path = Paths.get(vocabFile);
        List<String> allLines = null;
        try {
            allLines = Files.readAllLines(path, StandardCharsets.UTF_8);
        } catch (IOException e) {
            e.printStackTrace();
        }
        String[] vocal = new String[allLines.size()];
        for(int i=0;i<allLines.size();i++) {
            vocal[i] = allLines.get(i);
        }
        return vocal;
    }

    public static void updateModelFile(String modelPath,ByteBuffer modelBuffer) throws IOException {
        File file = new File(modelPath);
        FileChannel wChannel = new FileOutputStream(file, false).getChannel();
        modelBuffer.flip();
        wChannel.write(modelBuffer);
        wChannel.close();
    }

    public static void main(String[] args) throws IOException {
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
        String vocabFile = trainDataset.split(",")[1];
        String trainFile =trainDataset.split(",")[0];

//        String url = "null";
//        String flName = "/home/meng/zj10/fl/mindspore/mindspore/lite/albert.ms";
//        String modelPath = "/home/meng/zj10/fl/mindspore/mindspore/lite/albert.ms";
//        String flID = "32";
//        int batchSize = 16;
//        int epochs = 1;
//        int iterations = 2;
//        String trainDataset =  "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/0.tsv";
//        String testDataset =  "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/0.tsv";
//        EarlyStopMod earlyStopMod = EarlyStopMod.NotEarlyStop;
//        String task = "train";
//        boolean ifInteract = false;
//        String vocabFile =  "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/vocab.txt";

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
        System.out.println("[args] vocabFile: " + vocabFile);
        AsyncFLJob asyncFLJob = new AsyncFLJob();

        if (task.equals("train")) {
//            asyncFLJob.asyncFLJobRun(url, flName, modelPath, flID, batchSize, epochs, iterations, trainDataset, testDataset, earlyStopMod, ifInteract);
            String[] vocal = asyncFLJob.fileToList(vocabFile);
            asyncFLJob.modeTrainFromBuffer(trainDataset, vocal, modelPath, batchSize, epochs, EarlyStopMod.NotEarlyStop,1);
        } else if (task.equals("inference")) {
            asyncFLJob.modelInference(trainDataset, modelPath);
        } else {
            String[] vocal = asyncFLJob.fileToList(vocabFile);
            ByteBuffer modelPathBuf = loadModelFile(modelPath);
            asyncFLJob.modelInferenceSingleDataFromBuffer("push", modelPathBuf, vocal, 1, 3);
        }
      

    }
}
