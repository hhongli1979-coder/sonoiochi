# 快速入门（Lite）

<!-- TOC -->

- [快速入门（Lite）](#快速入门lite)
    - [概述](#概述)
    - [在android-studio中构建mindspore-lite端侧图像分类任务](#在android-studio中构建mindSpore-lite端侧图像分类任务)
        - [准备工作及运行环境说明](#准备工作及运行环境说明)
        - [构建及运行mindSpore-lite端侧图像分类项目](#构建及运行mindspore-lite端侧图像分类项目)  
    - [端侧图像分类示例程序详细说明](#端侧图像分类示例程序详细说明)
        - [端侧图像分类示例程序结构](#1.端侧图像分类示例程序结构)
        - [在android-studio中配置mindSpore-lite依赖项](#在android-studio中配置mindspore-lite依赖项)
        - [从mindspore-model-hub中下载及部署模型文件](#从mindspore-model-hub中下载及部署模型文件)
        - [在JNI层调用mindspore-lite C++ API实现端测推理](#在JNI层调用mindSpore-lite的c++-api实现端测推理)
    - [APP运行效果](#APP运行效果)    
    

<!-- /TOC -->

## 概述

快速入门MindSpore Lite，我们推荐您从端侧Android图像分类demo入手，以了解MindSpore Lite应用工程的构建、依赖项配置以及相关API的调用。     
本教程基于 MindSpore团队提供的 Android “端侧图像分类” 示例程序，演示了端侧部署的流程，首先选择图像分类模型，然后将模型转换成MindSpore lite模型格式，最后在端侧使用MindSpore lite推理模型。 在端侧模型推理部分说明了如何在端侧利用```MindSpore Lite C++ API```（Android JNI）以及MindSpore Lite 图像分类模型完成端侧推理，实现对设备摄像头捕获的内容进行分类，并在App图像预览界面中显示出最可能的分类结果。    
Android 图像分类示例程序链接：  
https://gitee.com/mindspore/mindspore/tree/master/model_zoo/official/lite  



## 在android-studio中构建mindspore Lite端侧图像分类任务

### 1.准备工作及运行环境说明

* 编译器 Android Studio ≥ 3.2 (推荐4.0+)
* NDK version 21.3
* Android SDK API ≥ 26
* OpenCV version ≥ 4.0.0

### 2.构建及运行mindspore Lite端侧图像分类项目

#### 步骤 1：在Android Studio中加载本示例源码，并安装相应的SDK（指定SDK版本后，由Android Studio自动安装）：  


![start_home](/images/lite_quick_start_home.png){:height="50%" width="50%"}


* 启动后，点击Android Studio的左上角 File-> Settings-> System Settings-> Android SDK，勾选相应的SDK。


![start_sdk](/images/lite_quick_start_sdk.png)


​    
* 勾选后，点击 “OK” Android Studio即可完成自动编译。

* （可选）若编译时出现NDK版本问题，可手动下载相应的NDK版本(本示例代码使用的NDK版本为21.3)，并在Project Structure 设置中指定SDK Location。  
NDK下载链接：https://developer.android.com/ndk/downloads?hl=zh-cn  


![project_structure](/images/lite_quick_start_project_structure.png)

下载后解压，并在``Android NDK location``处指定NDK的解压位置。


#### 步骤 3：在Android设备上运行图像分类应用程序

待项目构建完成后，通过USB连接真机调试，点击 Run 'app'即可在您的设备上运行本示例项目。

Android Studio连接真机调试参考链接如下：  
https://developer.android.com/studio/run/device?hl=zh-cn


## 端侧图像分类示例程序详细说明  


本端侧图像分类Android示例程序分为 ``JAVA层`` 和 ``JNI层``，其中，``JAVA层``主要通过利用``Android Camera 2 API`` 实现了摄像头获取图像帧，以及相应的图像处理等业务逻辑；``JNI层`` 则演示了``MindSpore Lite C++ API`` 的相关调用，包括：MindSpore模型读取、Session创建与图编译、RunGraph端测推理、图片转换读取等，最终实现了端侧连续图像分类功能。  
>（注：此处主要针对示例程序的JNI层，``MindSpore Lite C++ API`` 的调用进行详细说明，而JAVA层运用 ``Android Camera 2 API`` 实现开启设备摄像头以及图像帧处理等业务逻辑需读者具备一定的Android开发基础知识。）

**本章节内容如下：**  
* 端侧图像分类示例程序目录结构
* 在android-studio中配置mindspore-lite依赖项
* 从mindspore-model-hub中下载及部署模型文件
* 在JNI层调用 mindspore-lite C++ API 实现端测推理



### 1.端侧图像分类示例程序结构

```
app
|
├── libs # 存放MindSpore Lite依赖的库文件
│   └── arm64-v8a
│       ├── libopencv_java4.so
│       └── libmindspore-lite.so
│
├── opencv # opencv 相关依赖文件
│   └── ...
|
├── src/main
│   ├── assets # 资源文件
|   |   ├── model # 存放模型文件
|   |   ├── labels.txt # 标签文件
│   |   └── threshold.txt # 标签阈值文件
│   |
│   ├── cpp # 模型加载和预测主要逻辑封装类
|   |   ├── include # 存放MindSpore调用相关的头文件
|   |   |   └── ...
│   |   |
|   |   ├── MindSporeNetnative.cpp # MindSpore调用相关的jni方法
│   |   └── MindSporeNetnative.h # 头文件
│   |
│   ├── java # java层应用代码
│   │   └── com.huawei.himindsporedemo 
│   │       ├── gallery.classify # 图像处理及MindSpore jni调用相关实现
│   │       │   └── ...
│   │       └── obejctdetect # 开启摄像头及绘制相关实现
│   │           └── ...
│   │   
│   ├── res # 存放Android相关的资源文件
│   └── AndroidManifest.xml # Android配置文件
│
├── CMakeList.txt # cmake编译入口文件
│
└── ... # 其他Android配置文件
```


### 2.在android-studio中配置MindSpore Lite依赖项

Android JNI层MindSpore C++ API的调用需要相关库文件支持，将MindSpore Lite源码编译成``libmindspore-lite.so``库文件，详细``.so``库文件编译方法参见MindSpore Lite编译构建章节:      
（链接）    
MindSpore Lite团队提供已编译完成的AMR64、ARM32、x86等软件包，可根据需求直接下载使用:    
（链接）  

在Android Studio中将编译完成的``libmindspore-lite.so`` 库文件(可包含多个兼容架构)，分别放置在APP工程的 ``app/libs/ARM64-V8a`` 和 ``app/libs/armeabi-v7a`` 目录下（详见示例程序），并在应用的 ``build.gradle`` 文件中配置 cmake 编译支持，以及 arm64-v8a 和 armeabi-v7a 编译支持：　　

```
android{  
   defaultConfig{  
      externalNativeBuild{
         cmake{
            arguments "-DANDROID_STL=c++_shared" }
      }

   ndk{  
      abiFilters'armeabi-v7a', 'arm64-v8a'  
　　}  
} }
```

* 在``app/CMakeLists.txt`` 文件中建立``.so`` 或``.a`` 库文件链接（详细请见示例程序中的CMakeLists.txt）

```
# Set MindSpore Lite Dependencies.
include_directories(${CMAKE_SOURCE_DIR}/src/main/cpp/include/MindSpore)
add_library(mindspore-lite SHARED IMPORTED )
set_target_properties(mindspore-lite PROPERTIES
       IMPORTED_LOCATION "${CMAKE_SOURCE_DIR}/libs/libmindspore-lite.so")

# Set OpenCV Dependecies.
include_directories(${CMAKE_SOURCE_DIR}/opencv/sdk/native/jni/include)
add_library(lib-opencv SHARED IMPORTED )
set_target_properties(lib-opencv PROPERTIES
       IMPORTED_LOCATION "${CMAKE_SOURCE_DIR}/libs/libopencv_java4.so")

# Link target library.       
target_link_libraries(
    ...
    mindspore-lite
    lib-opencv
    ...
)
```

### 3.从MindSpore Model Hub中下载及部署模型文件
本示例程序中使用的终端图像分类模型文件为```mobilenet_v2.ms ```，放置在 ```app/src/main/assets``` 工程目录下。


### 4.在JNI层调用MindSpore Lite的c++-api实现端测推理
#### 利用MindSpore Lite C++ API推理流程详细如下：  

#### (1) 加载MindSpore模型文件，构建Context上下文、session会话以及用于推理的graph计算图；  
#### (2) 将输入图片转换为传入MindSpore模型的tensor格式；  
#### (3) 对输入tensor按照模型进行推理，获取输出tensor，并进行后处理。    

>（详细代码请参见 ``src/cpp/MindSporeNtive.cpp``）


* Create Context 创建并配置用于模型推理的上下文
```
lite::Context *context = new lite::Context;
context->cpu_bind_mode_ = lite::NO_BIND;
context->device_ctx_.type = lite::DT_CPU;
context->thread_num_ = numThread; //指定推理运行的线程数
```


* Create Session 创建会话，加载模型文件并构建用于推理的graph计算图
````
void MSNetWork::CreateSessionMS(char* modelBuffer, size_t bufferLen, std::string name, mindspore::lite::Context* ctx)
{
    CreateSession(modelBuffer, bufferLen, ctx); 
    session = mindspore::session::LiteSession::CreateSession(ctx);
    auto model = mindspore::lite::Model::Import(modelBuffer, bufferLen);
    int ret = session->CompileGraph(model);
}
````


* 将待检测图片数据转换为输入MindSpore模型的tensor

```
// 将JAVA层传入的Bitmap图片转换为用于OpenCV处理的Mat
BitmapToMat(env, srcBitmap, matImageSrc);
matImgPreprocessed = PreProcessImageData(matImageSrc); // 缩放图片大小等处理.

ImgDims inputDims; // 存储图像属性的临时变量.
inputDims.channel = matImgPreprocessed.channels();
inputDims.width = matImgPreprocessed.cols;
inputDims.height = matImgPreprocessed.rows;
float *dataHWC = new float[inputDims.channel * inputDims.width * inputDims.height]

// 将待检测的图像数据拷贝到dataHWC数组.
// 此处的dataHWC[image_size] 数组为输入MindSpore模型tensor的中间变量.
float *ptrTmp = reinterpret_cast<float *>(matImgPreprocessed.data);
for(int i = 0; i < inputDims.channel * inputDims.width * inputDims.height; i++){
   dataHWC[i] = ptrTmp[i];
}

// 将dataHWC[image_size]赋值给输入的tensor变量.
auto msInputs = mSession->GetInputs();
if (msInputs.size() == 0) {
   MS_PRINT("MindSpore error, msInputs.size() equals 0.");
   ret = lite::RET_ERROR;
}
auto inTensor = msInputs.front();
memcpy(inTensor->MutableData(), dataHWC,
    inputDims.channel * inputDims.width * inputDims.height * sizeof(float));
delete[] (dataHWC);
```

* Run Graph 图执行，端测推理.
  
```  
// 待模型及图片tensor数据加载完成后，运行推理.
auto status = session->RunGraph();
```

* 获取输出数据
```   
auto msOutputs = mSession->GetOutputs();
```

* 输出数据的后续处理
```
// 获取模型输出结果   
std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>>::iterator iter;
iter = msOutputs.begin();
auto brach1_string = iter->first;
auto branch1_tensor = iter->second;
int OUTPUTS_LEN = branch1_tensor[0]->ElementsNum();
float *temp_scores = static_cast<float * >(branch1_tensor[0]->MutableData());
float scores[RET_CATEGORY_SUM];
for (int i = 0; i < RET_CATEGORY_SUM; ++i) {
     scores[i] = temp_scores[i];
}
//转换为需要在APP中显示的文字信息. 
std::string retStr = "";
if (runnetRet == 0) {
    for (int i = 0; i < RET_CATEGORY_SUM; ++i) {
        if (scores[i] > 0.3){
             retStr += g_labels_name_map[i];
             retStr += ":";
             std::string score_str = std::to_string(scores[i]);
             retStr += score_str;
             retStr += ";";
          }
     }
} 

```



### APP运行效果

![result](images/lite_quick_start_app_result.png)

* 图片中左下角处的文字部分表示图像中物体的类别。
  
#### 