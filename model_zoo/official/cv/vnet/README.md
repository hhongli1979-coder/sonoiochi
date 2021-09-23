<ul>
<li><a href="#user-content-%E7%9B%AE%E5%BD%95" rel="nofollow">目录</a></li>
<li><a href="#user-content-lightcnn%E6%8F%8F%E8%BF%B0" rel="nofollow">VNet描述</a>
<ul>
<li><a href="#user-content-%E6%8F%8F%E8%BF%B0" rel="nofollow">描述</a></li>
</ul>
</li>
<li><a href="#user-content-%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84" rel="nofollow">模型架构</a></li>
<li><a href="#user-content-%E6%95%B0%E6%8D%AE%E9%9B%86" rel="nofollow">数据集</a></li>
<li><a href="#user-content-%E7%89%B9%E6%80%A7" rel="nofollow">特性</a>
<ul>
<li><a href="#user-content-%E6%B7%B7%E5%90%88%E7%B2%BE%E5%BA%A6" rel="nofollow">混合精度</a></li>
</ul>
</li>
<li><a href="#user-content-%E7%8E%AF%E5%A2%83%E8%A6%81%E6%B1%82" rel="nofollow">环境要求</a></li>
<li><a href="#user-content-%E5%BF%AB%E9%80%9F%E5%85%A5%E9%97%A8" rel="nofollow">快速入门</a></li>
<li><a href="#user-content-%E8%84%9A%E6%9C%AC%E8%AF%B4%E6%98%8E" rel="nofollow">脚本说明</a>
<ul>
<li><a href="#user-content-%E8%84%9A%E6%9C%AC%E5%8F%8A%E6%A0%B7%E4%BE%8B%E4%BB%A3%E7%A0%81" rel="nofollow">脚本及样例代码</a></li>
<li><a href="#user-content-%E8%84%9A%E6%9C%AC%E5%8F%82%E6%95%B0" rel="nofollow">脚本参数</a></li>
<li><a href="#user-content-%E8%AE%AD%E7%BB%83%E8%BF%87%E7%A8%8B" rel="nofollow">训练过程</a>
<ul>
<li><a href="#user-content-%E7%94%A8%E6%B3%95" rel="nofollow">用法</a>
<ul>
<li><a href="#user-content-ascend%E5%A4%84%E7%90%86%E5%99%A8%E7%8E%AF%E5%A2%83%E8%BF%90%E8%A1%8C" rel="nofollow">Ascend处理器环境运行</a></li>
</ul>
</li>
<li><a href="#user-content-%E7%BB%93%E6%9E%9C" rel="nofollow">结果</a>
<ul>
<li><a href="#user-content-ascend%E5%A4%84%E7%90%86%E5%99%A8%E7%8E%AF%E5%A2%83%E8%BF%90%E8%A1%8C-1" rel="nofollow">Ascend处理器环境运行</a></li>
</ul>
</li>
</ul>
</li>
<li><a href="#user-content-%E8%AF%84%E4%BC%B0%E8%BF%87%E7%A8%8B" rel="nofollow">评估过程</a>
<ul>
<li><a href="#user-content-%E7%94%A8%E6%B3%95-1" rel="nofollow">用法</a>
<ul>
<li><a href="#user-content-ascend%E5%A4%84%E7%90%86%E5%99%A8%E7%8E%AF%E5%A2%83%E8%BF%90%E8%A1%8C-2" rel="nofollow">Ascend处理器环境运行</a></li>
</ul>
</li>
<li><a href="#user-content-%E7%BB%93%E6%9E%9C-1" rel="nofollow">结果</a>
<ul>
<li><a href="#user-content-%E8%AE%AD%E7%BB%83%E5%87%86%E7%A1%AE%E7%8E%87" rel="nofollow">训练准确率</a></li>
</ul>
</li>
</ul>
</li>
</ul>
</li>
<li><a href="#user-content-%E6%A8%A1%E5%9E%8B%E6%8F%8F%E8%BF%B0" rel="nofollow">模型描述</a>
<ul>
<li><a href="#user-content-%E6%80%A7%E8%83%BD" rel="nofollow">性能</a>
<ul>
<li><a href="#user-content-%E8%AF%84%E4%BC%B0%E6%80%A7%E8%83%BD" rel="nofollow">评估性能</a></li>
</ul>
</li>
</ul>
</li>
<li><a href="#user-content-modelzoo%E4%B8%BB%E9%A1%B5" rel="nofollow">ModelZoo主页</a></li>
</ul>

<h1 id="user-content-vnet描述">VNet描述</h1>
<h2 id="user-content-描述">描述</h2>
<p></p>
<p>有关网络详细信息，请参阅<a href="https://arxiv.org/abs/1606.04797" rel="nofollow">论文</a><code>F  Milletari,  Navab N ,  Ahmadi S A . V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation[C]// 2016 Fourth International Conference on 3D Vision (3DV). IEEE, 2016.</code></p>
<h1 id="user-content-模型架构">模型架构</h1>
<p>轻量级的CNN网络结构，可在包含大量噪声的训练样本中训练人脸识别任务：</p>
<ul>
<li>在CNN的每层卷积层中引入了maxout激活概念，得到一个具有少量参数的Max-Feature-Map(MFM)。与ReLU通过阈值或偏置来抑制神经元的做法不同，MFM是通过竞争关系来抑制。不仅可以将噪声信号和有用信号分离开来，还可以在特征选择上起来关键作用。</li>
<li>该网络基于MFM，有5个卷积层和4个Network in Network（NIN）层。小的卷积核与NIN是为了减少参数，提升性能。</li>
<li>采用通过预训练模型的一种semantic bootstrapping的方法，提高模型在噪声样本中的稳定性。错误样本可以通过预测的概率被检测出来。</li>
<li>实验证明该网络可以在包含大量噪声的训练样本中训练轻量级的模型，而单模型输出256维特征向量，在5个人脸测试集上达到state-of-art的效果。且在CPU上速度达到67ms。</li>
</ul>
<h1 id="user-content-数据集">数据集</h1>
<p>训练集：微软人脸识别数据库（MS-Celeb-1M）。MS-Celeb-1M原数据集包含800多万张图像，LightCNN原作者提供了一份清洗后的文件清单MS-Celeb-1M_clean_list.txt，共包含79077个人，5049824张人脸图像。原数据集因侵权问题被微软官方删除，提供一个可用的<a href="https://hyper.ai/datasets/5543" rel="nofollow">第三方下载链接</a>。通过该连接下载数据集后，应使用<code>FaceImageCroppedWithAlignment.tsv</code>，即对齐后的数据。</p>
<p>训练集列表：原作者将清洗后的训练列表<code>MS-Celeb-1M_clean_list.txt</code>上传至<a href="http://pan.baidu.com/s/1gfxB0iB" rel="nofollow">Baidu Yun</a>, <a href="https://drive.google.com/file/d/0ByNaVHFekDPRbFg1YTNiMUxNYXc/view?usp=sharing" rel="nofollow">Google Drive</a>，以供下载。</p>
<p>测试集：LFW人脸数据集(Labeled Faces in the Wild)。LFW数据集共包含来自5749个人的13233张人脸图像。LightCNN原作者提供的对齐后的<a href="https://pan.baidu.com/s/1eR6vHFO" rel="nofollow">测试集链接</a>。</p>
<p>测试集列表：原作者并未提供测试集列表，只能根据原作者给出的测试结果反推测试集列表。首先下载<a href="http://www.cbsr.ia.ac.cn/users/scliao/projects/blufr/BLUFR.zip" rel="nofollow">blufr官方测试文件包</a>和<a href="https://github.com/AlfredXiangWu/face_verification_experiment/blob/master/results/LightenedCNN_B_lfw.mat" rel="nofollow">原作者测试结果</a>，将<code>blufr官方测试文件包</code>解压的文件夹，与<code>原作者测试结果--LightenedCNN_B_lfw.mat</code>、<code>LightCNN/src/get_list.py(本脚本提供)</code>放在同一个目录内，运行<code>python get_list.py</code>。</p>
<ul>
<li>
<p>下载训练集和测试及测试集。</p>
</li>
<li>
<p>将下载的训练集(tsv文件)转为图片集。运行脚本: <code>bash scripts/convert.sh --file_name FILE_PATH --output_path OUTPUT_PATH</code>。</p>
</li>
<li>
<p>数据集结构</p>
</li>
</ul>
<pre><code class="language-shell">.
└──data
    ├── FaceImageCroppedWithAlignment               # 训练数据集 MS-Celeb-1M
    │   ├── m.0_0zl
    │   ├── m.0_0zy
    │   ├── m.01_06j
    │   ├── m.0107_f
    │   ...
    │
    ├── lfw                                         # 测试数据集 LFW
    │   ├── image
    │   │   ├── Aaron_Eckhart
    │   │   ├── Aaron_Guiel
    │   │   ├── Aaron_Patterson
    │   │   ├── Aaron_Peirsol
    │   │   ├── Aaron_Pena
    │   │   ...
    │   │
    │   ├── image_list_for_blufr.txt                # lfw BLUFR protocols 测试图片列表
    │   └── image_list_for_lfw.txt                  # lfw 6,000 pairs 测试图片列表
    │
    └── MS-Celeb-1M_clean_list.txt                  # 清洗后的训练图片列表
</code></pre>