#pragma once
#include "byte_dfa_mask.hpp"

struct NumberDfa {
    static constexpr size_t states=9, absent=std::numeric_limits<size_t>::max()/2;
    static bool terminal(size_t s) { return s==2 || s==3 || s==5 || s==8; }
    static size_t step(size_t s,unsigned char c) {
        bool digit=c>='0' && c<='9';
        switch(s) {
        case 0: if(c=='-') return 1; [[fallthrough]];
        case 1: if(c=='0') return 2; if(c>='1' && c<='9') return 3; break;
        case 2: case 3:
            if(s==3 && digit) return 3;
            if(c=='.') return 4;
            if(c=='e'||c=='E') return 6;
            break;
        case 4: if(digit) return 5; break;
        case 5: if(digit) return 5; if(c=='e'||c=='E') return 6; break;
        case 6: if(c=='+'||c=='-') return 7; if(digit) return 8; break;
        case 7: case 8: if(digit) return 8; break;
        }
        return absent;
    }
};
using NumberMask=ByteDfaMask<NumberDfa>;
