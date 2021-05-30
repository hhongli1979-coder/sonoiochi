import sys

filename = "../ops_train.cfg"
epoch_number = 1
if (len(sys.argv) > 1):
  epoch_number = int(sys.argv[1])


with open(filename) as f:
    content = f.readlines()

for line in content:
  elements = line.split()
  if (len(elements) == 0) or (elements[0].find("#") == 0):
    continue
  model = elements[0]
  exec("import " + model + "_train_export")
  eval(model + "_train_export.export(epoch_number)")

