#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// Incremental recognition of one JSON string, including token boundaries inside
// UTF-8 scalars, escapes and surrogate pairs. Counts decoded Unicode scalars and
// the compact serializer's bytes, not the potentially longer escaped wire form.
class StringPrefix {
    enum class Mode { start, text, escape, hex, low_slash, low_u, utf8, done };
    Mode mode=Mode::start;
    size_t minimum,maximum,byte_limit,count=0,output_bytes=2;
    uint32_t scalar=0,high=0,utf8_minimum=0;
    unsigned remaining=0;
    static int hex(unsigned char c) {
        if(c>='0' && c<='9') return c-'0';
        if(c>='a' && c<='f') return c-'a'+10;
        if(c>='A' && c<='F') return c-'A'+10;
        return -1;
    }
    bool emit(uint32_t value) {
        if(value>0x10ffff || (value>=0xd800 && value<=0xdfff)) return false;
        size_t bytes=value<=0x7f?1:value<=0x7ff?2:value<=0xffff?3:4;
        if(value=='"' || value=='\\' || value=='\b' || value=='\f' || value=='\n' || value=='\r' || value=='\t') bytes=2;
        else if(value<0x20) bytes=6;
        if(count==maximum || bytes>byte_limit-output_bytes) return false;
        if(minimum>count+1 && minimum-count-1>byte_limit-output_bytes-bytes) return false;
        ++count; output_bytes+=bytes; mode=Mode::text;
        return true;
    }
    bool step(unsigned char c) {
        switch(mode) {
        case Mode::start:
            if(c!='"') return false;
            mode=Mode::text; return true;
        case Mode::done: return false;
        case Mode::text:
            if(c=='"') { if(count<minimum) return false; mode=Mode::done; return true; }
            if(count==maximum || output_bytes==byte_limit || c<0x20) return false;
            if(c=='\\') { mode=Mode::escape; return true; }
            if(c<0x80) return emit(c);
            if(c>=0xc2 && c<=0xdf) { scalar=c&0x1f; remaining=1; utf8_minimum=0x80; }
            else if(c>=0xe0 && c<=0xef) { scalar=c&0xf; remaining=2; utf8_minimum=0x800; }
            else if(c>=0xf0 && c<=0xf4) { scalar=c&7; remaining=3; utf8_minimum=0x10000; }
            else return false;
            mode=Mode::utf8; return true;
        case Mode::utf8:
            if(c<0x80 || c>0xbf) return false;
            if(remaining==2 && utf8_minimum==0x800 && ((scalar==0 && c<0xa0) || (scalar==0xd && c>0x9f))) return false;
            if(remaining==3 && utf8_minimum==0x10000 && ((scalar==0 && c<0x90) || (scalar==4 && c>0x8f))) return false;
            scalar=(scalar<<6)|(c&0x3f);
            if(--remaining) return true;
            return scalar>=utf8_minimum && emit(scalar);
        case Mode::escape:
            if(c=='u') { scalar=0; remaining=4; mode=Mode::hex; return true; }
            if(c=='"' || c=='\\' || c=='/') return emit(c);
            if(c=='b') return emit('\b'); if(c=='f') return emit('\f');
            if(c=='n') return emit('\n'); if(c=='r') return emit('\r'); if(c=='t') return emit('\t');
            return false;
        case Mode::hex: {
            int digit=hex(c); if(digit<0) return false;
            scalar=(scalar<<4)|static_cast<uint32_t>(digit);
            if(--remaining) return true;
            if(high) {
                if(scalar<0xdc00 || scalar>0xdfff) return false;
                auto value=0x10000+((high-0xd800)<<10)+(scalar-0xdc00);
                high=0; return emit(value);
            }
            if(scalar>=0xd800 && scalar<=0xdbff) { high=scalar; mode=Mode::low_slash; return true; }
            return emit(scalar);
        }
        case Mode::low_slash:
            if(c!='\\') return false;
            mode=Mode::low_u; return true;
        case Mode::low_u:
            if(c!='u') return false;
            scalar=0; remaining=4; mode=Mode::hex; return true;
        }
        return false;
    }
public:
    StringPrefix(size_t min_chars,size_t max_chars,size_t max_bytes):minimum(min_chars),maximum(max_chars),byte_limit(max_bytes) {
        if(minimum>maximum || byte_limit<2 || minimum>byte_limit-2)
            throw std::invalid_argument("No string fits declared bounds");
    }
    // Rejecting a candidate token must not mutate the accepted prefix.
    bool consume(const std::string& bytes) {
        auto next=*this;
        for(unsigned char c:bytes) if(!next.step(c)) return false;
        *this=next; return true;
    }
    bool complete() const { return mode==Mode::done; }
    size_t characters() const { return count; }
    size_t serialized_bytes() const { return output_bytes; }
};
