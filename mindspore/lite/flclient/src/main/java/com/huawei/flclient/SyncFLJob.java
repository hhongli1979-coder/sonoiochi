package com.huawei.flclient;

import static com.huawei.flclient.FLParameter.SLEEP_TIME;

public class SyncFLJob {
    private FLParameter flParameter = FLParameter.getInstance();

    public void flJObRun() {
        FLLiteClient client = new FLLiteClient();

        FLClientStatus curStatus;
        do {
            System.out.println("request flID: " + flParameter.getFlID());
            client.setInput(flParameter.getTrainDataset(), flParameter.getTrainBatchNum());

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
            if (flParameter.getTestDataset().equals("")){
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


    public void modelInference(String dataPath, String modelPath, int batchNum) {
        System.out.println("==========set input===========");
        System.out.println("[set input] " + "dataPath: " + dataPath + " batchNum: " + batchNum);
        LiteTrain train = LiteTrain.getInstance();
        train.setInput(dataPath, batchNum);
        System.out.println("===========model inference=============");
        try {
            float acc = train.inference(modelPath, batchNum);
            System.out.println("[model inference] acc: " + acc);
        } catch (Exception e) {
            e.printStackTrace();
            System.out.println("inference failed");
            throw new RuntimeException();
        }


    }

    public static void main(String[] args) {  // todo for test
        String trainDataset = args[0];
        int trainBatchNum = Integer.parseInt(args[1]);
        String testDataset = args[2];
        int testBatchNum = Integer.parseInt(args[3]);
        int trainDataSize = Integer.parseInt(args[4]);
        String flName = args[5];
        String modelPath = args[6];
        String flID = args[7];
        String ip = args[8];
        int port = Integer.parseInt(args[9]);
        String encryptLevel = args[10];
        boolean useElb = Boolean.parseBoolean(args[11]);
        int serverNum = Integer.parseInt(args[12]);
        String task = args[13];
        System.out.println("task: " + task);

        SyncFLJob syncFLJob = new SyncFLJob();
        if (task.equals("train")) {
            FLParameter flParameter = FLParameter.getInstance();
            flParameter.setTrainDataset(trainDataset);
            flParameter.setTrainBatchNum(trainBatchNum);
            flParameter.setTestDataset(testDataset);
            flParameter.setTestBatchNum(testBatchNum);
            flParameter.setTrainDataSize(trainDataSize);
            flParameter.setFlName(flName);
            flParameter.setModelPath(modelPath);
            flParameter.setFlID(flID);
            flParameter.setIp(ip);
            flParameter.setPort(port);
            flParameter.setEncryptLevel(encryptLevel);
            flParameter.setUseElb(useElb);
            flParameter.setServerNum(serverNum);
            syncFLJob.flJObRun();                                                  // for train in lite
        } else if (task.equals("inference")) {
            syncFLJob.modelInference(testDataset, modelPath, testBatchNum);        // for inference in lite
        }
    }
}
