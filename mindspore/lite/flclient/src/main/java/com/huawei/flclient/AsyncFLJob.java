package com.huawei.flclient;

public class AsyncFLJob {
    public AsyncFLJob() {}
    public void run(String[] args) {
        String url = args[0];
        String fl_name = args[1];
        String fl_id = args[2];
        String framework = args[3];

        int epochs = Integer.parseInt(args[4]);
        int iterations = Integer.parseInt(args[5]);

        int trainDataSize = Integer.parseInt(args[6]);
        int train_batch_num = Integer.parseInt(args[7]);
        String train_dataset = args[8];
        String test_dataset = args[9];
        int test_batch_num = Integer.parseInt(args[10]);

        // todo test
        System.out.println("[args] url: " + url);
        System.out.println("[args] fl_name: " + fl_name);
        System.out.println("[args] fl_id: " + fl_id);
        System.out.println("[args] framework: " + framework);
        System.out.println("[args] epochs: " + epochs);
        System.out.println("[args] fl_name: " + fl_name);
        System.out.println("[args] iterations: " + iterations);
        System.out.println("[args] trainDataSize: " + trainDataSize);
        System.out.println("[args] train_batch_num: " + train_batch_num);
        System.out.println("[args] train_dataset: " + train_dataset);
        System.out.println("[args] test_dataset: " + test_dataset);
        System.out.println("[args] test_batch_num: " + test_batch_num);

        AsyncFLClient client = new AsyncFLClient(url, fl_name, fl_id, framework, trainDataSize, epochs, train_batch_num, test_dataset, test_batch_num);
        client.initRuntimeResource();
        int curIter = 0;
        FLClientStatus curStatus;
        do {
            System.out.println("request fl_id: " + fl_id);
            // asyncGetModel
            {
                curStatus = client.requestAsyncGetModel();
                if (curStatus == FLClientStatus.RESTRAT) {
                    sleep(300);
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[AsyncGetModel] AsyncGetModel failed");
                    System.out.println("========================================================the total response of " + curIter+1 + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[AsyncGetModel] AsyncGetModel succeed");
            }

            curIter = client.getIteration();
            System.out.println(" curIter of getModel: " + curIter);

            //test combine model from server
            curStatus = client.testCombineModel();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[test] test failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[test] test succeed");


            // local train
            client.setInput(train_dataset, train_batch_num);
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
