import yaml

with open('pyboost_op.yaml', 'r') as file:
    data = yaml.load(file, Loader=yaml.FullLoader)

for item in data:
    for key in item.keys():
        if key == 'func':
            # to call pyboost all code
            print("call create pyboost op all code!")
        elif key == 'CPU':
            # to register specail launch func for CPU
            print("register specail launch func for CPU!")
        elif key == 'GPU':
            # to register special launch func for GPU
            print("register special launch func for GPU!")
        elif key == 'Ascend':
            # to register specail launch func for Ascend
            print("register specail launch func for Ascend!")
        else:
            print("pyboost op yaml error key: ", key)
