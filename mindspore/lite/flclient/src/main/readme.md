# FlClient接口说明

## 用例

`java/com/huawei/flclient/test/TestFLClient.java`

### 1 同步FLJob用例

````java
    /**
     * @param client           FlClient
     * @param train_dateset,   the path of the binary files for training model, which format must be NHWC, eg: "./train_data.bin,train_label.bin"
     * @param epoch,           training epoch num
     * @param train_batch_num, training batch num, and the batch_size cannot be modified
     * @param test_dataset,    the binary files for evaluate model preference, eg: "./test_data.bin,test_label.bin"
     * @param test_batch_num,  which is equal to the test_dataset size divided by batch_size
     */
    private void syncFLJobTest(FLClient client, String train_dateset, int epoch, int train_batch_num,
                               String test_dataset, int test_batch_num);
````

### 2 异步FLJob用例

````java
    /**
     * @param client           FlClient
     * @param train_dateset,   the binary files for training model
     * @param epoch,           training epoch num
     * @param train_batch_num, training batch num, and the batch_size cannot be modified
     * @param test_dataset,    the binary files for evaluate model preference
     * @param test_batch_num,  which is equal to the test_dataset size divided by batch_size
     */
    private void asyncFLJobTest(FLClient client, String train_dateset, int epoch, int train_batch_num,
                                String test_dataset, int test_batch_num) {
````



## 框架

### FLJob任务步骤

1. RequestFLJob，client和server交互验证

   

2. UpdateModel，client在本地训练后，push FeaturesMap至server

   训练接口

   ````java
   Train train = Train.getInstance();
   train.train(epoch, batch_num);
   ````

   请求报文

   ```java
   UpdateModel updateModel = UpdateModel.getInstance();
   byte[] updateModelBuffer = updateModel.getRequestUpdateFLJob(iteration);
   ```

   

3. GetModel

   server聚合后，请求聚合后的FeatureMap

   Request

   ```java
   byte[] buffer = getModel.getRequestGetModel(iteration);
   byte[] message = new byte[0];
   try {
       message = flCommunication.syncRequest(FLClient.this.url + "/getModel", buffer);
   } catch (IOException e) {
       e.printStackTrace();
   }
   ```

   Response，解析GetModel，并且更新训练FeaturesMap

   ```java
   Train train = Train.getInstance();
   train.updateFeatures(fms);
   ```