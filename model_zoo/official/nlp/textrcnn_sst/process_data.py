import pytreebank
import sys
import os

out_path = os.path.join('./data/SST', '{}.txt')
glove_path = "./data/glove.42B/glove.42B.300d.txt"
dataset = pytreebank.load_sst('./data/SST/trees')

# Store train, dev and test in separate files
for category in ['train', 'test', 'dev']:
    with open(out_path.format(category), 'w', encoding='utf-8') as outfile:
        for item in dataset[category]:
            outfile.write("{} {}\n".format(
                item.to_labeled_lines()[0][0],
                item.to_labeled_lines()[0][1]
            ))
# Print the length of the training set
print(len(dataset['train']))

# judge whether the glove file is pre-processed
glove_processed = False
with open(glove_path, 'r', encoding='utf-8') as f:
    line = f.readline()
    if line.startswith(','):
        pass
    else:
        glove_processed = True

# add size of vocab and size of word vector to first line of glove file
if not glove_processed:
    with open(glove_path, "r+", encoding='utf-8') as f:
        content = f.read()
        f.seek(0, 0)
        f.write('1917494 300\n'+content)