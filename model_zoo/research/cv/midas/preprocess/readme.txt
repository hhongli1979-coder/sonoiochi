#associate.py
#TUM数据集的处理函数，参数first_file为rgb.txt的路径，参数second_file为depth.txt的路径。其余参数默认。
#最终在associate.py同目录下生成ssociate.txt，将associate.txt放入数据集同目录下。
#
#
#deal.py
#Kitti数据集的处理函数，参数depth_path为数据集深度图的路径，参数image_path为原图的路径。txt_path为Eigen test split得到txt文件路径。
#最终在前一个目录路径下生成Kitti目录，Kiiti目录下生成最终数据集。
#
#Sintel数据集需分别下载image和depth图像然后合并在一个目录中。