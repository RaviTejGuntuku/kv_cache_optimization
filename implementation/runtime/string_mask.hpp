#pragma once
#include "byte_dfa_mask.hpp"

// Exactly the canonical JSON string encoding used by nlohmann's UTF-8 serializer:
// raw Unicode, short escapes when available, lowercase \u00xx for other controls.
// Restricting wire spellings does not restrict decoded Unicode string values.
struct StringDfa {
    static constexpr size_t states=16, absent=std::numeric_limits<size_t>::max()/2;
    static bool terminal(size_t s) { return s==2; }
    static size_t step(size_t s,unsigned char c) {
        bool continuation=c>=0x80 && c<=0xbf;
        switch(s) {
        case 0: return c=='"'?1:absent;
        case 1:
            if(c=='"') return 2;
            if(c=='\\') return 3;
            if(c>=0x20 && c<=0x7f) return 1;
            if(c>=0xc2 && c<=0xdf) return 9;
            if(c==0xe0) return 12;
            if(c==0xed) return 13;
            if((c>=0xe1 && c<=0xec) || (c>=0xee && c<=0xef)) return 10;
            if(c==0xf0) return 14;
            if(c==0xf4) return 15;
            if(c>=0xf1 && c<=0xf3) return 11;
            return absent;
        case 2: return absent;
        case 3:
            if(c=='"'||c=='\\'||c=='b'||c=='f'||c=='n'||c=='r'||c=='t') return 1;
            return c=='u'?4:absent;
        case 4: return c=='0'?5:absent;
        case 5: return c=='0'?6:absent;
        case 6: return c=='0'?7:c=='1'?8:absent;
        case 7: return (c>='0' && c<='7') || c=='b' || c=='e' || c=='f'?1:absent;
        case 8: return (c>='0' && c<='9') || (c>='a' && c<='f')?1:absent;
        case 9: return continuation?1:absent;
        case 10: return continuation?9:absent;
        case 11: return continuation?10:absent;
        case 12: return c>=0xa0 && c<=0xbf?9:absent;
        case 13: return c>=0x80 && c<=0x9f?9:absent;
        case 14: return c>=0x90 && c<=0xbf?10:absent;
        case 15: return c>=0x80 && c<=0x8f?10:absent;
        }
        return absent;
    }
};
using StringMask=ByteDfaMask<StringDfa>;
