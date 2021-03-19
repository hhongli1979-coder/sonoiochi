class Solution:
    def encoding_verify(self, str_input: str) -> int:
        str_len = len(str_input)
        res = 0 
        if str_len == 2:
            res = self.trans(str_input)
            if res < 128:
                return res
            return -1

        thresh = {1:[128, 191],2:[192, 192 + 31], 3:[224, 224 + 15], 4:[240, 240 + 7], 5:[248, 248+3], 6:[252, 252+1]}
        for i in range(0, str_len, 2):
            tmp_res = self.trans(str_input[i:i+2])
            res *= 64
            if(i == 0 and (tmp_res < thresh[str_len//2][0] or tmp_res > thresh[str_len//2][1])):
                return -1
            elif(i != 0 and (tmp_res < thresh[1][0] or tmp_res > thresh[1][1])):
                return -1
            if(i==0):
                res += tmp_res-thresh[str_len//2][0]
                print(tmp_res-thresh[str_len//2][0])
            else:
                print(tmp_res-thresh[1][0])
                res += tmp_res-thresh[1][0]
            print(res)
        return res

    def trans(self, str_input: str) -> int:
        res = 0
        trans_dict = {"A":10, "B":11, "C":12, "D":13, "E":14, "F":15}
        num_set = set("0123456789")
        for ch in str_input:
            res *= 16
            if ch in num_set:
                res += int(ch)
            else:
                res += trans_dict[ch]
        return res
    
            
        

if __name__ == "__main__":
    str_input = "E980A5"
    function = Solution()
    print(function.encoding_verify(str_input))
