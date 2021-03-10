# 联邦学习客户端接口

## java

#### FLClient:  

```java
1. getModel()  客户端请求获取加权平均后的模型参数
2. startFLJob() 启动联邦学习任务
3. updateModel() 客户端增量学习后，上传梯度
```


#### FLCommunication:

```java
  syncRequest() 同步通信请求接口

  asyncRequset() 异步通信请求接口
```

## JNI

*路径：/flcient/src/main/native/flearning.cpp*

```c++
  Java_com_huawei_flclient_Train_setInput((JNIEnv , jobject, jstring)  // 设置训练输入数据

  Java_com_huawei_flclient_Train_prepare(JNIEnv *env, jobject thiz)  // 初始化增量学习运行时系统，设置运行所需要的内存

  Java_com_huawei_flclient_Train_free() // 清理分配的运行时内存

  Java_com_huawei_flclient_UpdateModel_00024RequestUpdateModelBuilder_uploadFeatureMaps()  //上传fine tune后的模型参数
```

## 底层训练

​       路径：*flclient/src/main/native/include/lenet.h*

```c
// set input tensors

int lenet_SetInputs(const void **inputs, int num);  // set input tensors

const MicroTensorList *lenet_GetOutputs();   // get output tensors

void lenet_Init(void *weightBuffer, int weightSize);  // 初始化lenet模型增量学习运行时

unsigned int lenet_GetBufferSize();  // 获取lenet网络增量学习所需要的内存大小

void lenet_SetBuffer(void *buffer);  // 设置运行时内存

void lenet_Predict();  // 正向推理

unsigned int lenet_GetFeatureBufferSize();  // 获取要上传的参数数量

FeatureParam *lenet_GetFeatures(int *size);  // 获取要上传的参数

/**

 \* Train Function

 \* @param epoch, the train epoch

 \* @param iterations, the train data(contains lable, for example <predict_data, lable data>)'s count

 \* @param input_data, the address for train data

 \* @param use_train_param, default parameters already exists, such as the momentum, user can update these

 \* parameters to improve the accuracy

 \* @param paramter, the TrainParameter contains epsilon/beta1/beta2

 \* @return status

 */

int lenet_Train(const int epoch, const int iterations, bool use_train_param, const struct TrainParameter *parameter, const struct EarlyStop *early_stop);
```

