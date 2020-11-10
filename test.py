import mindspore.c_dataset as ds
from mindspore.c_dataset import RandomSampler, DistributedSampler, PKSampler, SequentialSampler, SubsetRandomSampler, WeightedRandomSampler
from mindspore.c_dataset.transforms.c_transforms import Duplicate
#dataset = ds.ImageFolderDataset("./tests/ut/data/dataset/testPK/data", sampler=None, extensions=None, class_indexing=None)
#dataset = ds.MnistDataset("./tests/ut/data/dataset/testMnistData", sampler=None)

# WHY we have num_samples in Cifar10?
dataset = ds.Cifar10Dataset("./tests/ut/data/dataset/testCifar10Data", sampler=SequentialSampler(num_samples=10))

def test(data):
    #print("imgae data is: {}".format(data))
    return data

dataset = dataset.zip(datasets=dataset)
dataset = dataset.map(operations=test, input_columns=["image"])
dataset = dataset.map(operations=[Duplicate()], input_columns=["label"], output_columns=["label", "label_dup"])
dataset = dataset.shuffle(2)
dataset = dataset.batch(5)
i = 0
for data in dataset.create_dict_iterator():
    i+=1
    print("data {} is {}".format(i, data["label"]))
i = 0
for data in dataset.create_tuple_iterator():
    i+=1
    print("data {} is {}".format(i, data[0]))
print("total row is: {}".format(i))