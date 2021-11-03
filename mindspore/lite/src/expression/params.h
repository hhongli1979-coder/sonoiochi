#ifndef __PARAMS_HPP__
#define __PARAMS_HPP__


#include <vector>
#include <iostream>
#include <fstream>

class Params {
    public:
    enum Mode {NORMAL,UNIFORM,ONES,ZEROS,NOT_SUPPORTED};
    std::vector<float> data_;
    int Fill(size_t size, Mode type);
    static Mode String2Enum(std::string);
    
    size_t Load(std::string file_name,size_t offset = 0) {
        return data_.size() * sizeof(float);
     }
    size_t Load(std::ifstream &s, int offset = 0) {
        return data_.size() * sizeof(float);
    }
};

#endif // __PARAMS_HPP__