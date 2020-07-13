import mindspore.c_dataset as ds
from mindspore.c_dataset import RandomSampler
dataset = ds.ImageFolderDataset("./tests/ut/data/dataset/testPK/data", sampler=None, extensions=None, class_indexing=None)
dataset = dataset.repeat(3)
dataset = dataset.batch(2)
i = 0
for data in dataset.create_dict_iterator():
    i+=1
    print(data)
print("#####total row is: {}".format(i))