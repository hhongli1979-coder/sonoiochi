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

/*
gets the size of chunk by dividing size of file by number of threads. 
We make sure that the size of chunk is divisible by 4 because we go through it in 4-byte jumps (bec we consider 1 int at a time in the chunk, and size of int is 4 bytes)
*/
long get_chunk_size(string file_name, long file_size, int num_threads) {
  long thread_size = (long)(file_size / num_threads);
  thread_size = thread_size - (long)(thread_size % 4);

  // IT HAS TO BE DIVISIBLE BY 4.
  assert(thread_size % 4 == 0);
  return thread_size;
}

long get_file_size(string file_name) {
  ifstream temp(file_name);
  temp.seekg(0, temp.end);
  long file_size = temp.tellg();
  return file_size;
}

/*
returns True if 4-byte integer num has a zero byte in it. Otherwise returns False.
*/
bool has_zero_byte(uint32_t num) {
  return (((num - 0x01010101u) & (~(num))) & 0x80808080u);
}

/*
returns True if 4-byte integer num has 1-byte key in it. Otherwise returns False.
*/
bool has_byte_value(uint32_t num, uint8_t key) {
  return has_zero_byte((num) ^ (0x01010101u * key));
}

class Chunk {
 public:
  // vars
  bool even_newline, odd_newline;
  long quotes;
  long starter[2]; // 0 is even, 1 is odd
  int num;

  uint32_t* buffer_int;
  unique_ptr<char[]> buffer; // for storing chunk's contents

  ifstream f;
  
  string file_name;
  long file_size, chunk_size, chunk_size_int;

  // funcs
  Chunk(int num_chunk, string global_file_name, long global_file_size, long global_chunk_size, long global_chunk_size_int);
  void read_file();
  void go_through_4bytes(long i);
  void go_through_chunk();
};

Chunk::Chunk(int num_chunk, string global_file_name, long global_file_size, long global_chunk_size, long global_chunk_size_int) {
  file_name = global_file_name;
  file_size = global_file_size;
  chunk_size = global_chunk_size;
  chunk_size_int = global_chunk_size_int;
  
  num = num_chunk;
  even_newline = false, odd_newline = false;
  quotes = 0;
  starter[0] = -1, starter[1] = -1;
  buffer = make_unique<char[]>(min(file_size - (long)(num * chunk_size), (long)(chunk_size)));
}

void Chunk::read_file() {
  f.open(file_name, ifstream::in);
  f.seekg(num * chunk_size, f.beg);
  f.read(buffer.get(), min(file_size - (long)(num * chunk_size), (long)(chunk_size)));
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
  uint8_t double_quotes = 34; // ASCII code
  uint8_t newline = 10; // ASCII code

  for (long i = 0; i < chunk_size_int; ++i) {
    if (
        ((!even_newline) && ((quotes & 1) == 0) && has_byte_value(buffer_int[i], newline))
        ||
        ((!odd_newline) && ((quotes & 1) == 1) && has_byte_value(buffer_int[i], newline))
        ||
        (has_byte_value(buffer_int[i], double_quotes))
      ) {
      go_through_4bytes(i);
    }
  }
}

void verify (vector<long> split_points, string file_name) {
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

vector<long> get_split_points(unique_ptr<Chunk> chunks[], int num_chunks, long chunk_size) {
  vector<long> split_points;

  long total_quotes = 0;
  total_quotes += chunks[0]->quotes;

  for (int i = 1; i < num_chunks; ++i) {
    if ((total_quotes & 1) && (chunks[i]->starter[1] != -1)) {
      split_points.push_back((long)(i * chunk_size) + chunks[i]->starter[1]);
    }
    else if (!(total_quotes & 1) && (chunks[i]->starter[0] != -1)) {
      split_points.push_back((long)(i * chunk_size) + chunks[i]->starter[0]);
    }

    total_quotes += chunks[i]->quotes;
  }

  return split_points;
}

vector<long> PandasUtil::read_csv_offset(string file_name, int num_threads=10) {

  long file_size = get_file_size(file_name);
  long chunk_size = get_chunk_size(file_name, file_size, num_threads);

  long chunk_size_int = (long)(chunk_size / 4);

  long num_chunks_long = (long)(ceil( (long)(file_size) / (long)(chunk_size) )); // chunk_size is calculated as file_size / num_threads, and num_threads is an integer, so num_chunks will be very close to num_threads.
  assert(num_chunks_long < num_threads + 1000);
  int num_chunks = (int)(num_chunks_long);

  unique_ptr<Chunk> chunks[num_chunks];
  #pragma omp parallel for
  for (int i = 0; i < num_chunks; ++i) {
    chunks[i] = make_unique<Chunk>(i, file_name, file_size, chunk_size, chunk_size_int);
  }

  #pragma omp parallel for
  for (int i = 0; i < num_chunks; ++i) {
    chunks[i]->go_through_chunk();
  }
  vector<long> split_points = get_split_points(chunks, num_chunks, chunk_size);
  return split_points;
}


int main(int argc, char** argv) {
  assert(argc == 3);
  string file_name = argv[1];
  int num_threads = (int) (strtol(argv[2], NULL, 10));
  
  vector<long> split_points = PandasUtil::read_csv_offset(file_name, num_threads);

  cout << "split_points is : ";
  for (int i = 0; i < split_points.size(); ++i) {
    cout << split_points[i] << ",";
  }
  cout << endl;

  return 0;
}
}  // namespace mindspore::dataset
