#pragma once
#include "byte_dfa_mask.hpp"

// Integer-value wire codec: a signed integer mantissa and optional nonnegative
// exponent. Fractions/negative exponents are unnecessary to express integer
// values. This is a wire normal form, not a restriction to machine integers.
struct IntegerDfa {
    static constexpr size_t states=7, absent=std::numeric_limits<size_t>::max()/2;
    static bool terminal(size_t s) { return s==2 || s==3 || s==6; }
    static size_t step(size_t s,unsigned char c) {
        bool digit=c>='0' && c<='9';
        switch(s) {
        case 0: if(c=='-') return 1; [[fallthrough]];
        case 1: return c=='0'?2:c>='1' && c<='9'?3:absent;
        case 2: return c=='e' || c=='E'?4:absent;
        case 3: return digit?3:c=='e' || c=='E'?4:absent;
        case 4: return c=='+'?5:digit?6:absent;
        case 5: return digit?6:absent;
        case 6: return digit?6:absent;
        }
        return absent;
    }
};
using IntegerMask=ByteDfaMask<IntegerDfa>;
