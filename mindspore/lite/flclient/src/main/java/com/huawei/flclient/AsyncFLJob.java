package com.huawei.flclient;

public class AsyncFLJob {
    public AsyncFLJob() {}
    public void run(String[] args) {
        String url = args[0];
        String flName = args[1];
        String modelPath = args[2];
        String flID = args[3];

        int epochs = Integer.parseInt(args[4]);
        int iterations = Integer.parseInt(args[5]);

        int trainDataSize = Integer.parseInt(args[6]);
        int trainBatchNum = Integer.parseInt(args[7]);
        String trainDataset = args[8];
        String testDataset = args[9];
        int testBatchNum = Integer.parseInt(args[10]);

        // todo test
        System.out.println("[args] url: " + url);
        System.out.println("[args] flName: " + flName);
        System.out.println("[args] modelPath: " + modelPath);
        System.out.println("[args] flID: " + flID);
        System.out.println("[args] epochs: " + epochs);
        System.out.println("[args] iterations: " + iterations);
        System.out.println("[args] trainDataSize: " + trainDataSize);
        System.out.println("[args] trainBatchNum: " + trainBatchNum);
        System.out.println("[args] trainDataset: " + trainDataset);
        System.out.println("[args] testDataset: " + testDataset);
        System.out.println("[args] testBatchNum: " + testBatchNum);

        AsyncFLClient client = new AsyncFLClient(url, flName, modelPath, flID, trainDataSize, epochs, trainBatchNum, testDataset, testBatchNum);
        int curIter = 0;
        FLClientStatus curStatus;
        do {
            curIter += 1;
            System.out.println("request flID: " + flID);
            // asyncGetModel
            {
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
            if (testDataset.equals("")){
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
            client.setInput(trainDataset, trainBatchNum);
            curStatus = client.localTrain();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[train] train failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[train] train succeed");

            // asyncUpdateModel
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

            System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");


        } while (curIter < iterations);

    }

    public void sleep(long millis) {
        try {
            Thread.sleep(millis);                 //1000 milliseconds is one second.
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    public static void main(String[] args) {  // todo for test
       AsyncFLJob asyncFLJob = new AsyncFLJob();
       asyncFLJob.run(args);
    }
}
