   # 推理



   ## 模型转换

   1. 准备模型文件。

      AIR模型为在昇腾910服务器上导出的模型，导出AIR模型的详细步骤请参见“模型训练”。

   2. 执行以下命令，进行模型转换。

      转换详细信息可查看转换脚本和对应的AIPP配置文件，转换命令如下。

      **bash convert/convert_om.sh** *air_path* *aipp_cfg_path* *om_path*

      | 参数          | 说明                                              |
      | ------------- | ------------------------------------------------- |
      | air_path      | 转换脚本AIR文件路径。                             |
      | aipp_cfg_path | AIPP配置文件路径。                                |
      | om_path       | 生成的OM文件名，转换脚本会在此基础上添加.om后缀。 |

      转换示例如下所示。

      ```
      # 转换DVPP模型
      bash convert/convert_om.sh xxx/ibnnet.air convert/aipp.cfg ibnnet
      ```

3. 将转换好的模型移动到存放模型的目录下。

   ```
   # 移动模型
   mv ibnnet.om data/model/
   ```



## mxBase推理

1. 编译工程。

   

   目前mxBase推理仅实现了基于DVPP方式推理。

   ```
   cd xxx/infer/mxbase
   bash build.sh
   ```

   

2. （可选）修改配置文件。

   

   可根据实际情况修改，配置文件位于“mxbase/src/main.cpp”中，可修改参数如下。

   ```
   namespace {
   const uint32_t DEVICE_ID = 0;	// 指定设备ID，默认为0，可根据实际情况调整
   const uint32_t CLASS_NUM = 1000;	// 推理类别总数
   const std::string RESULT_PATH = "./preds/"; 	// 推理结果保存路径
   const uint32_t TOP_K = 5;	//	最相似结果展示的项数
   const std::string MODEL_PATH = "../data/model/ibnnet.om";	// OM模型路径
   const std::string LABEL_PATH = "../data/config/imagenet1000_clsidx_to_label.names";	// 标签路径
   } // namespace
   ...
   ```

   

3. 运行推理服务。

   由于后处理使用的是mxVision的后处理库，因此要将其动态库路径导出到环境变量**LD_LIBRARY_PATH**中。

   **export** LD_LIBRARY_PATH=$MX_SDK_HOME/lib/modelpostprocessors/:$LD_LIBRARY_PATH

   运行推理服务（确保你的输出路径存在，否则会报错）。

   **./ibnnet**  *image_path*

   | 参数       | 说明                           |
   | ---------- | ------------------------------ |
   | image_path | 推理图片路径。如：“../data/”。 |

   

4. 观察结果。

   

   屏幕会打印推理结果，包括类别和置信度。推理结果示例如下所示。

   ```
   ...
   I0910 07:10:25.042511 165164 DvppWrapper.cpp:581] Image width= 336, height= 500, dataSize= 108681 bytes.
   I0910 07:10:25.044154 165164 DvppWrapper.cpp:542] Decode successfully.
   I0910 07:10:25.044173 165164 IbnnetDvpp.cpp:108] Format : 1
   I0910 07:10:25.050745 165164 Resnet50PostProcess.cpp:73] Start to Process Resnet50PostProcess.
   I0910 07:10:25.051259 165164 Resnet50PostProcess.cpp:120] End to Process Resnet50PostProcess.
   I0910 07:10:25.051271 165164 IbnnetDvpp.cpp:201] image path../../../../data//ILSVRC2012_val_00003146.JPEG
   I0910 07:10:25.051276 165164 IbnnetDvpp.cpp:205] file path for saving result ./preds/ILSVRC2012_val_00003146.res
   I0910 07:10:25.051313 165164 IbnnetDvpp.cpp:217]  className:bearskin, busby, shako confidence:24.9688 classIndex:439
   I0910 07:10:25.051324 165164 IbnnetDvpp.cpp:217]  className:military uniform confidence:14.1094 classIndex:652
   I0910 07:10:25.051331 165164 IbnnetDvpp.cpp:217]  className:pickelhaube confidence:11.1016 classIndex:715
   I0910 07:10:25.051337 165164 IbnnetDvpp.cpp:217]  className:fur coat confidence:8.77344 classIndex:568
   I0910 07:10:25.051342 165164 IbnnetDvpp.cpp:217]  className:teddy, teddy bear confidence:8.72656 classIndex:850
   ...
   ```

   推理结果以文本格式保存，路径为“../preds/xxx.res”。内容格式如下所示。

   ```
   439 652 715 568 850
   ```



## MindX SDK推理

1. 编译后处理代码。

   

   使用mxVision的后处理库，“$MX_SDK_HOME/lib/modelpostprocessors/libresnet50postprocess.so”。

   

2. （可选）修改配置文件。

   

   1. 可根据实际情况修改pipeline文件。

      ```
      ├── config
      │   ├── ibnnet.cfg
      │   ├── ibnnet.pipeline # PIPELINE文件
      │   ├── imagenet1000_clsidx_to_label.names
      │   └── imagenet_label.json  
      ```

      下面对ibnnet.pipeline文件修改作简要说明。

      ```
      {
          "im_ibnnet": {
              "stream_config": {
                  "deviceId": "0"		# 指定推理卡，要与挂载到容器中的卡一致
              },
              "appsrc0": {
                  "props": {
                      "blocksize": "409600"
                  },
                  "factory": "appsrc",
                  "next": "mxpi_imagedecoder0"
              },
              "mxpi_imagedecoder0": {
                  "factory": "mxpi_imagedecoder",
                  "next": "mxpi_imageresize0"
              },
              "mxpi_imageresize0": {
                  "props": {
                      "resizeType": "Resizer_Stretch",
                      "resizeHeight": "256",
                      "resizeWidth": "256",
                      "interpolation": "3"
                  },
                  "factory": "mxpi_imageresize",
                  "next": "mxpi_tensorinfer0"
              },
              "mxpi_tensorinfer0": {
                  "props": {
                      "dataSource": "mxpi_imageresize0",
                      "modelPath": "../data/model/ibnnet.om"   # 模型文件路径
                  },
                  "factory": "mxpi_tensorinfer",
                  "next": "mxpi_classpostprocessor0"
              },
              "mxpi_classpostprocessor0": {
                  "props": {
                      "dataSource": "mxpi_tensorinfer0",
                      "postProcessConfigPath": "../data/config/ibnnet.cfg", # 后处理配置文件
                      "labelPath": "../data/config/imagenet1000_clsidx_to_label.names", # 标签文件
                      "postProcessLibPath": "/home/data/xd_mindx/mxVision/lib/modelpostprocessors/libresnet50postprocess.so" # 后处理动态链接库路径
                  },
                  "factory": "mxpi_classpostprocessor",
                  "next": "mxpi_dataserialize0"
              },
              "mxpi_dataserialize0": {
                  "props": {
                      "outputDataKeys": "mxpi_classpostprocessor0"
                  },
                  "factory": "mxpi_dataserialize",
                  "next": "appsink0"
              },
              "appsink0": {
                  "props": {
                      "blocksize": "4096000"
                  },
                  "factory": "appsink"
              }
          }
      }
      
      ```

   2. 可根据实际情况修改后处理配置文件。

      其配置文件在 “data/config/”目录下。

      ```
      # 后处理的配置参数可根据应用需求进行调整
      CLASS_NUM=1000			# 推理类别数
      SOFTMAX=false			# 是否使用SOFTMAX
      TOP_K=5					# 取最相似的类别数
      ```

   

3. 模型推理。

   

   1. 确定sdk/main.py中的pipeline文件路径是否正确。

      ```
      PL_PATH = '../data/config/ibnnet.pipeline'
      ```

   2. 执行推理。

      切换到sdk目录下，执行推理脚本。

      **bash run.sh**  *image_path* *result_path*

      | 参数        | 说明                                  |
      | ----------- | ------------------------------------- |
      | image_path  | 推理图片路径。如：“../data/”。        |
      | result_path | 存放推理结果的路径。如："./result/"。 |

      

   3. 查看推理结果。

      推理结果存放在"./result"目录下，每个图片对应一个文本文件，里面存放了对应的推理结果。

      例如：

      ```
      # cat ./result/ILSVRC2012_val_00011115.res
      653 686 447 494 463
      ```

   

4. 执行精度测试。

   

   精度结果是在ImageNet2012上进行的，DVPP方式推理，后处理配置文件应配置为 “data/config/ibnnet.cfg”。脚本示例如下。

   ```
   python3.7 eval_by_sdk.py ../sdk/result/ ../data/config/imagenet_label.json ./ result
   ```

   脚本接受四个参数，依次是推理结果路径，验证集标签对照文件路径，存放结果的路径，输出文件名。

   

5. 查看性能结果。

   

   ```
   # python3.7 show.py result
   
   ================================
   Overall statistical evaluation
   --------------------------------
   Number of images :  50000
   Number of classes :  5
   --------------------------------
   Top1 accuracy :  77.15%
   Top2 accuracy :  87.05%
   Top3 accuracy :  90.66%
   Top4 accuracy :  92.56%
   Top5 accuracy :  93.77%
   ================================
   
   ```

   | 参数              | 说明                          |
   | ----------------- | ----------------------------- |
   | Number of images  | 推理图片数量。                |
   | Number of classes | TOP_K的最大值。               |
   | Topx accuracy     | 使用TOP_K=x时可以获得的精度。 |
