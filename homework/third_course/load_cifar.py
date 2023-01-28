import cv2
import mindspore.dataset as ds
import mindspore.dataset.vision as vision

# Pad到(36, 36)，随机Crop到(32, 32)
random_crop = vision.RandomCrop((32, 32), (4, 4, 4, 4))
# Resize到(128, 128)
resize = vision.Resize((512, 512))
# 随机翻转
random_horizontal = vision.RandomHorizontalFlip()
# 随机调整颜色
random_color = vision.RandomColorAdjust(brightness=(0.8, 1), contrast=(0.8, 1), saturation=(0.3, 1))

# 定义数据流水线
dataset_dir = "cifar-10-batches-bin"
dataloader = ds.Cifar10Dataset(dataset_dir)
dataloader = dataloader.map([random_crop, resize, random_horizontal, random_color], input_columns="image")

# 启动数据预处理
count = 0
for data in dataloader.create_dict_iterator(output_numpy=True):
    # print(data)
    image = data["image"]
    print('success')
    cv2.imwrite(f'image{count}.png', image)
    # cv2.imshow("win", image)
    # cv2.waitKey()
    count += 1
    if count > 5:
      break