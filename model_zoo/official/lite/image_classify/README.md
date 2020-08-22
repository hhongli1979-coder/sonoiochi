## 概述

在Android设备上使用MindSpore Lite可以完成端侧图像分类任务。

本样例演示了如何在端侧利用MindSpore Lite C++ API（Android JNI），结合MindSpore Lite图像分类模型文件，完成端侧推理，实现对设备摄像头所捕获的图像内容进行分类，并在APP摄像头预览界面中，显示出图像最可能的分类结果。过程中，使用Android Studio构建MindSpore Lite连续图像分类任务。

## 准备工作及运行环境

- 编译器 Android Studio >= 3.2
- NDK version 21.3
- Android SDK API >= 21
- OpenCV version >= 3.4.0 （示例代码中已集成）

## APP构建及运行

1. 在Android Studio中加载本样例源码，并安装相应的SDK（指定SDK版本后，由Android Studio自动安装）。  

    ![start_home](/images/lite_quick_start_home.png)

    启动后，点击Android Studio的左上角`File -> Settings -> System Settings -> Android SDK`，勾选相应的`SDK`。

    ![start_sdk](/images/lite_quick_start_sdk.png)
        
    勾选后，点击“OK”，Android Studio即可完成自动编译。

    （可选）若编译时出现NDK版本问题，可手动下载相应的NDK版本（本示例代码使用的NDK版本为21.3），并在`Project Structure`设置中指定`SDK Location`，NDK下载链接：<https://developer.android.com/ndk/downloads?hl=zh-cn>。

     ![project_structure](/images/lite_quick_start_project_structure.png)

     下载后解压，并在`Android NDK location`处指定NDK的解压位置。

3. 在Android设备上运行应用，通过USB连接端侧设备调试，等待程序加载完成后，点击`Run 'app'`即可运行本示例项目。
Android Studio连接端侧设备进行调试，参考链接：<https://developer.android.com/studio/run/device?hl=zh-cn>。

## 示例代码详细说明  

本端侧图像分类Android应用程序分为JAVA层和JNI层，其中，JAVA层利用Android Camera 2 API实现摄像头获取图像帧，以及相应的图像处理等业务逻辑；JNI层则演示了MindSpore Lite C++ API的相关调用，包括MindSpore Lite模型读取、Session创建与图编译、RunGraph端测推理、图片转换读取等，最终实现了端侧连续图像分类功能。  
> 此处主要针对示例程序的JNI层中MindSpore Lite C++ API的调用进行详细说明，而JAVA层运用Android Camera 2 API实现开启设备摄像头以及图像帧处理等业务逻辑，需读者具备一定的基础知识。

### 示例项目的主要目录和文件

```
app
|
├── libs # 存放MindSpore Lite依赖的库文件
│   ├── arm64-v8a 
│   │   └── libmindspore-lite.so
│   └── armeabi-v7a 
│       └── libmindspore-lite.so
│
├── newlib # ndk编译完成生成的库文件
|   |        (Android Studio编译完成后自动生成)
│   ├── arm64-v8a 
│   │   └── libmlkit-label-MS.so
│   └── armeabi-v7a 
│       └── libmlkit-label-MS.so
│
├── opencv # opencv相关库文件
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


### 编译及配置库文件

JNI层MindSpore C++ API的调用需要相关库文件支持，将MindSpore Lite源码编译成`libmindspore-lite.so`或者`libmindspore-lite.a`库文件，详细方法参见编译构建章节（链接）。MindSpore Lite提供已编译完成的AMR64和ARM32软件包，也可直接下载使用：（链接）  

在Android Studio中将编译完成后的`libmindspore-lite`库文件（包括AMR64和ARM32两个库文件），分别放置在APP工程的`app/libs/ARM64-V8a`和`app/libs/armeabi-v7a`目录下（详见示例程序），并在应用的`build.gradle`文件中配置CMake编译支持，以及arm64-v8a和armeabi-v7a编译支持。　　

```
android{  
   defaultConfig{  
      externalNativeBuild{
         cmake{
            arguments "-DANDROID_STL=c++_shared"  
            cppFlags "-std=c++11 -fexceptions -02 
            -ffunction-sections -fdata-sections -lz -wl,
            --gc-sections -fvisibility=hidden
            -fvisibility-inlines-hidden -flto=full " }
      }

   ndk{  
      abiFilters'armeabi-v7a', 'arm64-v8a'  
　　}  
} }
```

在`app/CMakeLists.txt`文件中建立`.so`或`.a`库文件链接（详细请见示例程序中的`CMakeLists.txt`文件）。

```
add_library(mindspore-lite SHARED IMPORTED )
set_target_properties(mindspore-lite PROPERTIES
       IMPORTED_LOCATION "${CMAKE_SOURCE_DIR}/libs/libmindspore-lite.so")

# Link target library.       
target_link_libraries(
    ...
    mindspore-lite
    ...
)
```


### 端测推理

在程序的JNI层调用MindSpore Lite C++ API实现端测推理。推理流程详细如下，详细代码请参考`src/cpp/MindSporeNtive.cpp`文件。

1. 创建并配置用于模型推理的上下文。

    ```
    lite::Context *context = new lite::Context;
    context->cpu_bind_mode_ = lite::NO_BIND;
    context->device_ctx_.type = lite::DT_CPU;
    context->thread_num_ = numThread;
     //指定推理运行的线程数
    ```

2. 创建会话，加载模型并构建用于推理的计算图。

    ````
    void MSNetWork::CreateSessionMS(char* modelBuffer, size_t bufferLen, std::string name, mindspore::lite::Context* ctx)
    {
        CreateSession(modelBuffer, bufferLen, ctx); 
        session = mindspore::session::LiteSession::CreateSession(ctx);
        auto model = mindspore::lite::Model::Import(modelBuffer, bufferLen);
        int ret = session->CompileGraph(model);
    }
    ````

4. 将待检测图片数据转换为输入MindSpore Lite模型的tensor。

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
    // 此处的dataHWC[image_size] 数组为输入MindSpore Lite模型tensor的中间变量.
    float *ptrTmp = reinterpret_cast<float *>(matImgPreprocessed.data);
    for(int i = 0; i < inputDims.channel * inputDims.width * inputDims.height; i++){
        dataHWC[i] = ptrTmp[i];
    }

    // 将dataHWC[image_size]赋值给输入的tensor变量.
    auto msInputs = session->GetInputs();
    auto inTensor = msInputs.front(); 
    memcpy(inTensor->MutableData(), dataHWC, image_size); 
    ```
   
5. 图执行，端测推理。
   
    ```  
    // 待模型及图片tensor数据加载完成后，运行推理.
    auto status = session->RunGraph();
    ```
   
6. 获取输出数据。

    ```   
    auto msOutputs = mSession->GetOutputs(); 
    ```
    
7. 输出数据的后续处理。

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

APP运行效果如下图所示，图片中左下角处的文字部分分别表示：运行时延、图像中物体的类别。

![result](/images/lite_quick_start_app_result.png)
