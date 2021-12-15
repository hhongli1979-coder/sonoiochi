#include <iostream>
#include <memory>
#include <fstream>
#include <vector>
#include <string>
#include <assert.h>
#include <cmath> // for ceil
#include <stdlib.h> // for strtol
#include "minddata/dataset/pandas/pandas_util.h"

using namespace std;
namespace mindspore::dataset {
size_t numThreads;
const uint8_t double_quotes = 34;
const uint8_t newline = 10;



long get_chunkSize(string file_name, long fileSize) {
  long threadSize = (long)(fileSize / numThreads);
  threadSize = threadSize - (long)(threadSize % 4);

  // IT HAS TO BE DIVISIBLE BY 4.
  assert(threadSize % 4 == 0);
  return threadSize;
}

long get_fileSize(string file_name) {
  ifstream temp(file_name);
  temp.seekg(0, temp.end);
  long fileSize = temp.tellg();
  return fileSize;
}

string file_name;
long fileSize;
long chunkSize;
long chunkSizeInt;
int numChunks;


void make_globals(string cmd_line_file) {
  file_name = cmd_line_file;

  fileSize = get_fileSize(file_name);
  chunkSize = (long)(get_chunkSize(file_name, fileSize));

  chunkSizeInt = (int)(chunkSize / 4);

  numChunks = (int)(ceil( (long)(fileSize) / (long)(chunkSize) ));
}


/*

TODO:

find the appropriate threshold to start using this script - use binary search, comparing with the regular reading
I wonder how UTF-8 csv files are stored compared to ASCII csv files

ASSUMPTIONS:

OS allows multiple ifstream objects
that reading from a file using multi-threading is faster than single-threadx
CSV has ASCII.
some chars at the end of CSV file will be ignored - but it shouldn't affect the results.
OS cached the file

*/





bool hasZeroByte(uint32_t num) {
  return (((num - 0x01010101u) & (~(num))) & 0x80808080u);
}

bool hasByteValue(uint32_t num, uint8_t key) {
  return hasZeroByte((num) ^ (0x01010101u * key));
}

class Chunk {
 public:
  // vars
  bool even_newline, odd_newline;
  long quotes;
  long starter[2]; // 0 is even, 1 is odd
  int num;

  uint32_t* buffer_int;
  unique_ptr<char[]> buffer;

  ifstream f;

  // funcs
  Chunk(int num);
  void read_file();
  void go_through_4bytes(long i);
  void go_through_chunk();
};

Chunk::Chunk(int num_chunk) {
  num = num_chunk;
  even_newline = false, odd_newline = false;
  quotes = 0;
  starter[0] = -1, starter[1] = -1;
  buffer = make_unique<char[]>(min(fileSize - (long)(num * chunkSize), (long)(chunkSize)));
}

void Chunk::read_file() {
  f.open(file_name, ifstream::in);
  f.seekg(num * chunkSize, f.beg);
  f.read(buffer.get(), min(fileSize - (long)(num * chunkSize), (long)(chunkSize)));
  f.close();
  buffer_int = (uint32_t*)(buffer.get());
}

void Chunk::go_through_4bytes(long i) {
  for (long j = i*4; j < i*4+4; ++j) {
    if (buffer[j] == '\n') {
      if (starter[quotes & 1] == -1) {
        starter[quotes & 1] = j;
        if (quotes & 1) {
          odd_newline = true;
        }
        else {
          even_newline = true;
        }
      }
    }
    else if (buffer[j] == '\"') {
      quotes += 1;
    }
  }
}

void Chunk::go_through_chunk() {

  read_file();

  for (long i = 0; i < chunkSizeInt; ++i) {
    if (
        ((!even_newline) && ((quotes & 1) == 0) && hasByteValue(buffer_int[i], newline))
        ||
        ((!odd_newline) && ((quotes & 1) == 1) && hasByteValue(buffer_int[i], newline))
        ||
        (hasByteValue(buffer_int[i], double_quotes))
      ) {
      go_through_4bytes(i);
    }
  }
}

void verify (vector<long> split_points) {

  ifstream g(file_name);

  bool fail = false;
  for(int i = 0; i < split_points.size(); ++i) {
    g.seekg(split_points[i], g.beg);
    char ch;
    g.get(ch);
    if (ch != '\n') {
      fail = true;
      cout << "split_points num :" << i << " failed" << endl;
    }
  }
  if (fail) {
    cout << "failed" << endl;
  }
  else {
    cout << "passed" << endl;
  }
}


vector<long> get_split_points(unique_ptr<Chunk> chunks[]) {
  vector<long> split_points;

  long total_quotes = 0;
  total_quotes += chunks[0]->quotes;

  for (int i = 1; i < numChunks; ++i) {
    if ((total_quotes & 1) && (chunks[i]->starter[1] != -1)) {
      split_points.push_back((long)(i * chunkSize) + chunks[i]->starter[1]);
    }
    else if (!(total_quotes & 1) && (chunks[i]->starter[0] != -1)) {
      split_points.push_back((long)(i * chunkSize) + chunks[i]->starter[0]);
    }

    total_quotes += chunks[i]->quotes;
  }

  return split_points;
}

vector<long> PandasUtil::read_csv_offset(string filename, int num_threads=10) {

  numThreads = num_threads;

  make_globals(filename);

  unique_ptr<Chunk> chunks[numChunks];
  #pragma omp parallel for
  for (int i = 0; i < numChunks; ++i) {
    chunks[i] = make_unique<Chunk>(i);
  }

  #pragma omp parallel for
  for (int i = 0; i < numChunks; ++i) {
    chunks[i]->go_through_chunk();
  }
  vector<long> split_points = get_split_points(chunks);
  // verify(split_points);


  return split_points;
}


int main(int argc, char** argv) {

  assert(argc == 3);

  // cout << "argc is : " << argc << endl;
  // cout << "argv is : " << argv[0] << " ;;; " << argv[1] << endl;
  // cout << endl << endl;

  file_name = argv[1];
  numThreads = strtol(argv[2], NULL, 10);
  // cout << "file_name is : " << file_name << endl;

  // file_name = "file/addresses.csv";

  vector<long> split_points = PandasUtil::read_csv_offset(file_name, numThreads);

  cout << "split_points is : ";
  for (int i = 0; i < split_points.size(); ++i) {
    cout << split_points[i] << ",";
  }
  cout << endl;

  return 0;
}
}  // namespace mindspore::dataset
