#pragma once
#include <string>
#include <stdexcept>
#include <algorithm>

// Check JSON numeric syntax and mathematical integrality without floating point,
// exponent expansion, or big-integer arithmetic. Preserve the original lexeme.
inline std::string number_text(const std::string& input, bool integer) {
    auto bad=[](){ throw std::invalid_argument("Expected JSON number of the requested type"); };
    auto begin=input.find_first_not_of(" \t\r\n"), end=input.find_last_not_of(" \t\r\n");
    if(begin==std::string::npos) bad();
    std::string s=input.substr(begin,end-begin+1), digits;
    size_t p=0, fractional=0;
    auto digit=[&](){ return p<s.size() && s[p]>='0' && s[p]<='9'; };
    if(s[p]=='-') ++p;
    if(!digit()) bad();
    if(s[p]=='0') digits+=s[p++];
    else while(digit()) digits+=s[p++];
    if(p<s.size() && s[p]=='.') {
        ++p; if(!digit()) bad();
        while(digit()) { digits+=s[p++]; ++fractional; }
    }
    // Only the exponent's relation to the mantissa length matters for integrality.
    size_t exponent=0, cap=s.size()+1; bool negative=false;
    if(p<s.size() && (s[p]=='e'||s[p]=='E')) {
        ++p;
        if(p<s.size() && (s[p]=='+'||s[p]=='-')) negative=s[p++]=='-';
        if(!digit()) bad();
        while(digit()) { exponent=std::min(cap,exponent*10+static_cast<size_t>(s[p++]-'0')); }
    }
    if(p!=s.size()) bad();
    if(integer) {
        size_t last=digits.find_last_not_of('0');
        if(last!=std::string::npos) {
            size_t trailing=digits.size()-1-last;
            if(negative ? trailing<fractional+exponent : trailing+exponent<fractional) bad();
        }
    }
    return s;
}
