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

package com.huawei.flclient.test;

import com.huawei.flclient.EncryptLevel;
import com.huawei.flclient.FLLiteClient;

public class TestFLClient {

    public static void main(String[] args) {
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
        FLLiteClient client = new FLLiteClient(ip, port, fl_name, fl_id, ifAsync, encryptLevel, use_elb, serverNum, train_batch_num, test_dataset, test_batch_num, trainDataSize);
        client.initRuntimeResource();

//        String train_dataset = "/home/user1/gitdir/master/mindspore/lite/flclient/src/main/resources/data_mindir_case1_2/data_bin_new/f0049_32/f0049_32_train_data.bin," +
//                "/home/user1/gitdir/master/mindspore/lite/flclient/src/main/resources/data_mindir_case1_2/data_bin_new/f0049_32/f0049_32_train_label.bin";
//        String test_dataset = "/home/user1/gitdir/master/mindspore/lite/flclient/src/main/resources/data_mindir_case1_2/data_bin_new/f0049_32/f0049_32_test_data.bin," +
//                "/home/user1/gitdir/master/mindspore/lite/flclient/src/main/resources/data_mindir_case1_2/data_bin_new/f0049_32/f0049_32_test_label.bin";
        int epoch = 100;
//        int train_batch_num = 11;
//        int test_batch_num = 1;
        syncFLJobTest(client, train_dataset, epoch, train_batch_num, test_dataset, test_batch_num);


        /*
        MultiLayout layout = new MultiLayout();
        layout.setClient(client);
        layout.setListener();
        */
    }

    /**
     * @param client           FlClient
     * @param train_dateset,   the path of the binary files for training model, which format must be NHWC, eg: "./train_data.bin,train_label.bin"
     * @param epoch,           training epoch num
     * @param train_batch_num, training batch num, and the batch_size cannot be modified
     * @param test_dataset,    the binary files for evaluate model preference, eg: "./test_data.bin,test_label.bin"
     * @param test_batch_num,  which is equal to the test_dataset size divided by batch_size
     */
    private static void syncFLJobTest(FLLiteClient client, String train_dateset, int epoch, int train_batch_num,
                                      String test_dataset, int test_batch_num) {
        int iterations = 100;
        client.setInput(train_dateset, train_batch_num);
        for (int i = 0; i < iterations; ++i) {
            client.syncFLJob(epoch, train_batch_num);
        }

        client.setInput(test_dataset, test_batch_num);
        client.evaluate();
    }

    /**
     * @param client           FlClient
     * @param train_dateset,   the binary files for training model
     * @param epoch,           training epoch num
     * @param train_batch_num, training batch num, and the batch_size cannot be modified
     * @param test_dataset,    the binary files for evaluate model preference
     * @param test_batch_num,  which is equal to the test_dataset size divided by batch_size
     */
    private static void asyncFLJobTest(FLLiteClient client, String train_dateset, int epoch, int train_batch_num,
                                       String test_dataset, int test_batch_num) {
        client.setInput(train_dateset, train_batch_num);
        client.startFLJob();
        client.setInput(test_dataset, test_batch_num);
        client.evaluate();
    }
}
