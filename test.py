import mindspore.c_dataset as ds
from mindspore.c_dataset import RandomSampler
from mindspore.c_dataset.transforms.c_transforms import Duplicate
dataset = ds.ImageFolderDataset("./tests/ut/data/dataset/testPK/data", sampler=None, extensions=None, class_indexing=None)

def test(data):
    print("###############")
    print(data)
    return data
dataset = dataset.map(operations=test, input_columns=["image", "label"], output_columns=["image", "label"])
dataset = dataset.map(operations=[Duplicate()], input_columns=["label"], output_columns=["label", "label_dup"])
dataset = dataset.batch(2)
i = 0
for data in dataset.create_dict_iterator():
    i+=1
    #print(data)
print("#####total row is: {}".format(i))