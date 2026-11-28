#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <stdexcept>
#include <unordered_set>
#include <vector>

// Syntax-only JSON parsing for unconstrained extra values. Number lexemes never
// pass through floating point. Iterative frames avoid a hidden recursion cap.
struct RawObject {
    std::string compact;
    std::vector<std::string> keys;
};
inline RawObject parse_raw_json(const std::string& input, bool object_only=false) {
    using Json = nlohmann::ordered_json;
    struct Frame { char kind; int state; std::unordered_set<std::string> keys; };
    std::vector<Frame> stack;
    RawObject output; size_t pos=0;
    auto bad=[](){ throw std::invalid_argument("Invalid JSON or duplicate object key"); };
    auto whitespace=[&](){ while(pos<input.size() && (input[pos]==' '||input[pos]=='\n'||input[pos]=='\r'||input[pos]=='\t')) ++pos; };
    auto digit=[&](){return pos<input.size() && input[pos]>='0' && input[pos]<='9';};
    auto string=[&]() {
        size_t start=pos++;
        bool closed=false;
        while(pos<input.size()) {
            char c=input[pos++];
            if(c=='\\') { if(pos==input.size()) bad(); ++pos; }
            else if(c=='"') { closed=true; break; }
        }
        if(!closed) bad();
        Json v=Json::parse(input.substr(start,pos-start));
        output.compact+=v.dump();
        return v.get<std::string>();
    };
    auto value=[&]() {
        whitespace(); if(pos==input.size()) bad();
        char c=input[pos];
        if(c=='{'||c=='[') { output.compact+=c; ++pos; stack.push_back(Frame{c,0,{}}); }
        else if(c=='"') { string(); }
        else if(c=='t'||c=='f'||c=='n') {
            std::string word=c=='t'?"true":c=='f'?"false":"null";
            if(input.compare(pos,word.size(),word)!=0) bad();
            pos+=word.size(); output.compact+=word;
        } else {
            size_t start=pos;
            if(c=='-') ++pos;
            if(!digit()) bad();
            if(input[pos]=='0') ++pos;
            else while(digit()) ++pos;
            if(pos<input.size() && input[pos]=='.') { ++pos; if(!digit()) bad(); while(digit()) ++pos; }
            if(pos<input.size() && (input[pos]=='e'||input[pos]=='E')) {
                ++pos; if(pos<input.size() && (input[pos]=='+'||input[pos]=='-')) ++pos;
                if(!digit()) bad(); while(digit()) ++pos;
            }
            output.compact+=input.substr(start,pos-start);
        }
    };
    whitespace(); if(pos==input.size()||(object_only && input[pos]!='{')) bad();
    value();
    while(!stack.empty()) {
        whitespace(); if(pos==input.size()) bad();
        auto &frame=stack.back(); char c=input[pos];
        if(frame.kind=='{') {
            if(frame.state==0||frame.state==4) {
                if(c=='}' && frame.state==0) { ++pos; output.compact+='}'; stack.pop_back(); continue; }
                if(c!='"') bad();
                std::string key=string();
                if(!frame.keys.insert(key).second) bad();
                if(stack.size()==1) output.keys.push_back(key);
                frame.state=1;
            } else if(frame.state==1) {
                if(c!=':') bad(); ++pos; output.compact+=':'; frame.state=2;
            } else if(frame.state==2) { frame.state=3; value(); }
            else if(c==',') { ++pos; output.compact+=','; frame.state=4; }
            else if(c=='}') { ++pos; output.compact+='}'; stack.pop_back(); }
            else bad();
        } else {
            if(frame.state==0||frame.state==2) {
                if(c==']' && frame.state==0) { ++pos; output.compact+=']'; stack.pop_back(); continue; }
                frame.state=1; value();
            } else if(c==',') { ++pos; output.compact+=','; frame.state=2; }
            else if(c==']') { ++pos; output.compact+=']'; stack.pop_back(); }
            else bad();
        }
    }
    whitespace(); if(pos!=input.size()) bad();
    return output;
}

inline RawObject parse_extra_object(const std::string& input) { return parse_raw_json(input,true); }

// Source metadata is not executable IR. Validate its JSON syntax without
// converting its numeric lexemes to machine floats, then omit it from the IR
// parser. This also rejects duplicate artifact members rather than overwriting.
inline std::string without_root_member(const std::string& input,const std::string& omitted) {
    using Json=nlohmann::ordered_json;
    const std::string wire=parse_raw_json(input,true).compact;
    std::string result="{";size_t pos=1;bool first=true;
    while(wire[pos]!='}') {
        size_t begin=pos++;
        while(wire[pos]!='"') {if(wire[pos]=='\\') ++pos;++pos;}
        ++pos;
        auto key=Json::parse(wire.substr(begin,pos-begin)).get<std::string>();
        ++pos; // colon, already validated
        size_t depth=0;bool quoted=false;
        while(pos<wire.size()) {
            char c=wire[pos];
            if(quoted) {if(c=='\\') ++pos;else if(c=='"') quoted=false;}
            else if(c=='"') quoted=true;
            else if(c=='{' || c=='[') ++depth;
            else if(depth==0 && (c==',' || c=='}')) break;
            else if(c=='}' || c==']') --depth;
            ++pos;
        }
        if(key!=omitted) {if(!first) result+=',';first=false;result+=wire.substr(begin,pos-begin);}
        if(wire[pos]==',') ++pos;
    }
    return result+'}';
}
