import json
import sys
import getopt
import re

def pettt_text(input, output, with_data):
    print("in_file %s" % input)
    print("out_file %s" % output)
    print("with_data %s" % with_data)
    outputlines = []
    print("reading %s into python" % input)
    with open(input) as json_file:
        graph = json.load(json_file)

    output_data = []
    all_tensors = []
    all_nodes = []
    all_inputindex = [{'inputIndex' : graph['inputIndex']}]
    all_outputindex = [{'outputIndex' : graph['outputIndex']}]

    i = 0
    for tensor in graph['allTensors']:
        if('data' in tensor):
            tensor['datasize'] = len(tensor['data'])
            tensor['data'] = []
            # if(with_data == "false"):
            #     tensor['data'] = []
            tensor_dict = {}
            tensor_dict['tensor%s' % i] = tensor
            all_tensors.append(tensor_dict)
            i += 1
    i = 0
    for node in graph['nodes']:
        node_dict = {}
        node_dict['node%s' % i] = node
        all_nodes.append(node_dict)
        i += 1
    output_data.append(all_inputindex)
    output_data.append(all_outputindex)
    output_data.append(all_nodes)
    output_data.append(all_tensors)
    with open(output, 'w') as outfile:
        json.dump(output_data, outfile, indent=4)

def main(argv):
    infile = ''
    outfile = ''
    with_data = ''
    try:
        opts, args = getopt.getopt(argv, "hi:o:d", ["ifile=", "ofile=", "data="])
    except getopt.GetoptError:
        print('excetion')
        sys.exit(2)
    for opt, arg in opts:
        if opt == '-h':
            print('-i <in_file> -o <out_file> --d <true/false>')
            sys.exit()
        elif opt == '-i':
            infile = arg
        elif opt == '-o':
            outfile = arg
        elif opt == '-d':
            with_data = arg

    pettt_text(infile, outfile, with_data)

if __name__ == "__main__":
    main(sys.argv[1:])
