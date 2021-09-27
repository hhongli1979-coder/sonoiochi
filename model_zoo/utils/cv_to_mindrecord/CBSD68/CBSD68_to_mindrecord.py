"""write CBSD68 data to mindrecord file"""
import os
import numpy as np
from mindspore.mindrecord import FileWriter


CBSD68_TRAIN_PATH = "dataset/cbsd68"

MINDRECORD_TRAIN_FILE_NAME = "output_CBSD68/train.mindrecord"

#get file name
train_image_name=[]

"""get train data from dataset"""
for file in os.listdir(CBSD68_TRAIN_PATH):     
    if file.endswith(".png"):
        train_image_name.append(file)

# train
def get_data_as_dict_train():

    for line in train_image_name:
        data={}
        image_path=os.path.join(os.path.join(CBSD68_TRAIN_PATH,line))
        image_content=open(image_path, "rb")
        image_bytes = image_content.read()
        image_content.close()
        data["image"] = image_bytes 
        data["image_name"] = line         
        yield data
<<<<<<< HEAD
    
=======


>>>>>>> e183a4d38b (mindrecord)
def gen_mindrecord():
    # train to mindrecord
    fw_train = FileWriter(MINDRECORD_TRAIN_FILE_NAME)
    schema = {"image": {"type": "bytes"},
              "image_name": {"type": "string"}
             }
    fw_train.add_schema(schema, "CBSD68 dataset")

    get_data_iter_train= get_data_as_dict_train()
    
    batch_size = 68
    transform_count_train = 0

    data_list_train = []
    
    for _ in range(batch_size):
        data_list_train.append(get_data_iter_train.__next__())
        transform_count_train+= 1
    fw_train.write_raw_data(data_list_train)
    print(">> transformed {} train record...".format(transform_count_train))

    fw_train.commit()
    print(">>generated successfully")
<<<<<<< HEAD
=======


>>>>>>> e183a4d38b (mindrecord)
def main():
    # generate mindrecord
    print(">> begin generate mindrecord")
    gen_mindrecord()

if __name__ == "__main__":
    main()
