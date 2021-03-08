import os
import shutil
current_path = os.path.abspath(os.path.dirname(__file__))


def deal_crnn_data(data_dir, task):
    data_path = os.path.join(current_path, data_dir+"/"+task)
    save_path = os.path.join(current_path, data_dir+"/"+task+"_converted")

    #if os.path.exists(save_path):
    #    shutil.rmtree(save_path)
    #os.makedirs(save_path)

    map_dict = {}
    total_txt = 0
    has_digit = False
    has_upper = False
    has_lower = False
    for file in os.listdir(data_path):
        if file.endswith(".txt"):
            total_txt += 1
            with open(os.path.join(data_path, file), "r") as annot:
                annotation = annot.read()
            for s in annotation:
                if s.isdigit():
                    has_digit = True
                if s.isupper():
                    has_upper = True
                if s.islower():
                    has_lower = True
            map_dict[file.split(".txt")[0]] = annotation


    total_pic = 0
    for name, annot in map_dict.items():
        total_pic += 1
        #shutil.copyfile(os.path.join(data_path, name+".jpg"), os.path.join(save_path, name+"_"+annot+".jpg"))
        os.rename(os.path.join(data_path, name+".jpg"), os.path.join(data_path, name+"_"+annot+".jpg"))
        os.remove(os.path.join(data_path, name+".txt"))
    info = ""
    if has_digit:
        info += " has digit"
    if has_upper:
        info += " has upper"
    if has_lower:
        info += " has lower"
    print(f"[INFO] Completed!, {data_dir} in {task}, total annotation num is {total_txt}, "
          f"total picturn num is {total_pic} ", info)



if __name__ == "__main__":
    data_dir_all = ["data1", "data2", "data3"]
    task_all = ["test", "train"]
    for data_dir in data_dir_all:
        for task in task_all:
            deal_crnn_data(data_dir, task)
