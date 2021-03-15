package com.huawei.flclient;

public class SyncFLJob {
        public SyncFLJob() {}
        public void runMicro (String[] args) {
        String train_dataset = args[0];
        int train_batch_num = Integer.parseInt(args[1]);
        String test_dataset = args[2];
        int test_batch_num = Integer.parseInt(args[3]);
        int trainDataSize = Integer.parseInt(args[4]);
        String fl_name = args[5];
        String fl_id = args[6];
        String ip = args[7];
        int port = Integer.parseInt(args[8]);
        boolean ifAsync = Boolean.parseBoolean(args[9]);
        EncryptLevel encryptLevel = EncryptLevel.valueOf(args[10]);
        boolean use_elb = Boolean.parseBoolean(args[11]);
        int serverNum = Integer.parseInt(args[12]);

        FLClient client = new FLClient(ip, port, fl_name, fl_id, ifAsync, encryptLevel, use_elb, serverNum, train_batch_num, test_dataset, test_batch_num, trainDataSize);  //10.113.216.106:6668
        client.initRuntimeResource();

        int iterations = 0;
        int epochs = 0;
        int batchSize = 0;
        int curIter = 0;

        FLClientStatus curStatus;
        do {
            System.out.println("request fl_id: " + fl_id);
            client.setInput(train_dataset, train_batch_num);

            // startFLJob
            {
                curStatus = client.startFLJob();
                if (curStatus == FLClientStatus.RESTRAT) {
                    sleep(300);
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[startFLJob] startFLJob failed");
                    System.out.println("========================================================the total response of " + curIter+1 + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[startFLJob] startFLJob succeed");
                iterations = client.getIterations();
                epochs = client.getEpochs();
                batchSize = client.getBatchSize();
                curIter = client.getIteration();
                // todo test
                System.out.println("[startFLJob] iterations: " + iterations);
                System.out.println("[startFLJob] epochs: " + epochs);
                System.out.println("[startFLJob] batchSize: " + batchSize);
                System.out.println("[startFLJob] curIter: " + curIter);
            }

            // todo zs : need add: Synchronously start the <create mask> and <train>.

            // create mask
            curStatus = client.getFeatureMask();
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[Encrypt] create mask failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }

            // train
            curStatus = client.localTrain();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[train] train failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[train] train succeed");

            // updateModel
            curStatus = client.updateModel();
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[updateModel] updateModel failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[updateModel] updateModel succeed");

            // unmasking
            curStatus = client.unMasking();
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[Encrypt] unmasking failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }


            // getModel
            curStatus = client.getModel();
            while (curStatus == FLClientStatus.WAIT) {
                sleep(300);
                curStatus = client.getModel();
            }
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[getModel] getModel failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[getModel] getModel succeed");


            //test combine model from server
            curStatus = client.testCombineModel();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[test] test failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[test] test succeed");

            System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");

        } while (curIter < iterations);
    }

    public void run(String[] args) {
        String train_dataset = args[0];
        int train_batch_num = Integer.parseInt(args[1]);
        String test_dataset = args[2];
        int test_batch_num = Integer.parseInt(args[3]);
        int trainDataSize = Integer.parseInt(args[4]);
        String fl_name = args[5];
        String fl_id = args[6];
        String ip = args[7];
        int port = Integer.parseInt(args[8]);
        boolean ifAsync = Boolean.parseBoolean(args[9]);
        EncryptLevel encryptLevel = EncryptLevel.valueOf(args[10]);
        boolean use_elb = Boolean.parseBoolean(args[11]);
        int serverNum = Integer.parseInt(args[12]);

        FLLiteClient client = new FLLiteClient(ip, port, fl_name, fl_id, ifAsync, encryptLevel, use_elb, serverNum, train_batch_num, test_dataset, test_batch_num, trainDataSize);  //10.113.216.106:6668
//        client.initRuntimeResource();

        int iterations = 0;
        int epochs = 0;
        int batchSize = 0;
        int curIter = 0;

        FLClientStatus curStatus;
        do {
            System.out.println("request fl_id: " + fl_id);
            client.setInput(train_dataset, train_batch_num);

            // startFLJob
            {
                curStatus = client.startFLJob();
                if (curStatus == FLClientStatus.RESTRAT) {
                    sleep(300);
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    System.out.println("[startFLJob] startFLJob failed");
                    System.out.println("========================================================the total response of " + curIter+1 + ": " + curStatus + "======================================================================");
                    break;
                }
                System.out.println("[startFLJob] startFLJob succeed");
                iterations = client.getIterations();
                epochs = client.getEpochs();
                batchSize = client.getBatchSize();
                curIter = client.getIteration();
                // todo test
                System.out.println("[startFLJob] iterations: " + iterations);
                System.out.println("[startFLJob] epochs: " + epochs);
                System.out.println("[startFLJob] batchSize: " + batchSize);
                System.out.println("[startFLJob] curIter: " + curIter);
            }

            // todo zs : need add: Synchronously start the <create mask> and <train>.

            // create mask
            curStatus = client.getFeatureMask();
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[Encrypt] create mask failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }

            // train
            curStatus = client.localTrain();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[train] train failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[train] train succeed");

            // updateModel
            curStatus = client.updateModel();
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[updateModel] updateModel failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[updateModel] updateModel succeed");

            // unmasking
            curStatus = client.unMasking();
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[Encrypt] unmasking failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }


            // getModel
            curStatus = client.getModel();
            while (curStatus == FLClientStatus.WAIT) {
                sleep(300);
                curStatus = client.getModel();
            }
            if (curStatus == FLClientStatus.RESTRAT) {
                sleep(300);
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[getModel] getModel failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[getModel] getModel succeed");


            //test combine model from server
            curStatus = client.testCombineModel();
            if (curStatus == FLClientStatus.FAILED) {
                System.out.println("[test] test failed");
                System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");
                break;
            }
            System.out.println("[test] test succeed");

            System.out.println("========================================================the total response of " + curIter + ": " + curStatus + "======================================================================");

        } while (curIter < iterations);
    }


    public void finish() {
            //need todo
        System.out.println("======================early stop===========================");
        System.exit(0);
    }

    public void sleep(long millis) {
        try {
            Thread.sleep(millis);                 //1000 milliseconds is one second.
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    public static void main(String[] args) {  // todo for test
        SyncFLJob syncFLJob = new SyncFLJob();
//        syncFLJob.runMicro(args);    // for train in micro
        syncFLJob.run(args);         // for train in lite
    }
}
