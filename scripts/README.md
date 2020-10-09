## 算子报错定位对应脚本源码
- ### 一、文档功能与适用场景
  在MindSpore进行计算调试，遇到算子报错时，用户希望能够通过报错信息查找到对应的python源码。现有的算子编译(PreCompileProcessFailed)和执行失败(run task error)只是将算子名字打印到终端，无法直接指出用户代码中算子调用处的行号。本文的主要目的为指导用户通过算子的报错信息，然后在anf图文件里找到对应算子的源码。 
  <br>此指导文档适合运行在 **Ascend硬件** 环境下的计算，且忽略算子融合场景和算子反向报错的情况。
- ### 二、解析流程与辅助工具使用
 1. 查找对应源码行号的主要解析流程为：
   <br> ① 获取报错算子的全称Full_name(Full_name由scope和算子名组成，scope名会以Default或Gradients开头，Default表示正向， Gradients表示反向,这里我们只关注Default的情况)。
   <br> ② 获取报错算子的输入输出属性等信息。
   <br> ③ 通过Full_name和输入输出信息在[0-10]_validate.dat文件中找到对应的算子和对应的代码行号。

 2. 算子报错时使用脚本的3步操作：
  脚本工具路径: https://gitee.com/mindspore/dashboard/wikis/960667?doc_id=960667&sort_id=2914521
   <br> ① 用户在训练脚本里设置context.set_context(mode=context.GRAPH_MODE, save_graphs=True), 进行图文件的保存。
   <br> ② 用户在执行代码时将日志信息定向到文件中，使用方法为：python xxx.py &> log_name &
   <br> ③ 通过辅助脚本解析报错算子全称、输入输出信息、同时尝试查找对应代码行号。
   <br> &nbsp;  脚本名： **find_error_operator_in_code.py** 
   <br> &nbsp;  执行方式:
    ```
    python3 find_error_operator_in_code.py 
            --log_path [the path of log, default is the current path](option)
            --log_name [the file name of log](required, log_name)
    ```
 3. 解析效果
  <br> 解析文件时通常有3种情况：
  <br> ① 全匹配(算子名称、输入输出的shape与dtype都匹配时)：
  <br> ![show_info](https://images.gitee.com/uploads/images/2020/0929/103916_029bdd83_7345960.png "info_exp.PNG")
  <br> ② 单匹配(算子名称匹配、但只匹配输入或输出的shape与dtype都匹配时):
  <br> ![info_show_single_match](https://images.gitee.com/uploads/images/2020/0929/110004_83a4c7ed_7345960.png "info_show_single_match.PNG")
  <br> ③ 未匹配(未匹配到算子名称，或者匹配算子名称但输入输出未匹配时):
  <br> ![unmatch_info](https://images.gitee.com/uploads/images/2020/0930/095605_d81394b2_7345960.png "unmatch_info.PNG")
 4. 手动代码查找
  <br> 这里还会存在些特殊情况，例如用户在源码中调用框架提供的nn.cell网络层，会发现查找出来的为框架里的代码行号。此时用户需要前两步查找出来的full_name和shape信息回到源码中查找。
  <br> 举个例子进行说明，如何手动在代码中查找指定full_name和shape算子，如下例子中，可以观察到其scope: Default/network/network/aspp/aspp_pooling, 算子: ResizeNearestNeighbor，输入的shape为[8, 256, 1, 1]， dtype为float32.
  <br> 查看以下用户定义的代码，通过scope: Default/network/network/aspp/aspp_pooling。scope中会存在Default、network自动填充，Default表示正向，network为网络名，可以从主结构依次查看，由network/aspp可定位到算子的定义与调用处分别为26行与31行，继续由network/aspp/aspp_pooling，可以定位到定义与调用处分别为4行与8行，然后通过算子名ResizeNearestNeighbor可以定位至定义与调用处分别为16行与19行。最后若存在相同scope下存在相同的算子名时，需要通过输入的shape和dtype进行进一步判断。

    ```
      1 class ASPP(nn.Cell):
      2     def __init__(self):
      3         super(ASPP, self).__init__()
      4         self.aspp_pooling = ASPPPooling()
      5         self.drop = nn.Dropout(0.3)
      6
      7     def construct(self, x):
      8         x5 = self.aspp_pooling(x)
      9         x = self.drop(x)
     10         return x
     11
     12 class ASPPPooling(nn.Cell):
     13     def __init__(self):
     14         super(ASPPPooling, self).__init__()
     15         self.shape = P.Shape()
     16         self.resizenearestneighbor = P.ResizeNearestNeighbor((size[2], size[3]), True)
     17     def construct(self, x):
     18         size = self.shape(x)
     19         out = self.resizenearestneighbor(out)
     20         return out
     21
     22 # 主结构
     23 class DeepLabV3(nn.Cell):
     24     def __init__(self, phase='train', num_classes=21, output_stride=16, freeze_bn=False):
     25         super(DeepLabV3, self).__init__()
     26         self.aspp = ASPP()
     27         self.shape = P.Shape()
     28
     29     def construct(self, x):
     30         size = self.shape(x)
     31         out = self.aspp(out)
     32         return out
    ```
