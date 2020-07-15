#ifndef MINDSPORE_GENERAL_BITPACKING_H
#define MINDSPORE_GENERAL_BITPACKING_H
#include <stack>
#include <queue>
#include <vector>
#include <cassert>
#include <stdint.h>

namespace mindspore {
namespace lite {
class BitPack{
public:
    explicit BitPack(const uint8_t& bitbum = 8);
    ~BitPack() = default;
    void BitPacking(const std::vector<uint8_t>& originDataVec, std::vector<uint8_t>& packedDataVec);
    void UnPack(uint8_t bitnum, uint8_t& packedData, std::vector<uint8_t> &originData, std::queue<bool>& unpackBitData);
private:
    void UnPackFromUint8ToOrigin(uint8_t& n, std::queue<bool>& unpackBitData);
    void PackFromOriginToUint8(std::stack<bool>& ans, std::vector<uint8_t>& packedDataVec);
    void DoBinary(uint8_t& n, std::stack<bool>& ans, std::vector<uint8_t>& packed_data_vec);
    uint8_t bitnum;
};    
}    
}

#endif