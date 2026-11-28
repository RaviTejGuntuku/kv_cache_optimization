#pragma once
#include "string_mask.hpp"
#include <nlohmann/json.hpp>
#include <map>
#include <utility>

// Product of the canonical UTF-8 JSON codec and a decoded-code-point counter.
// Built once per mask domain; the token loop only consults the resulting tables.
// With no upper bound, counts saturate at the lower bound.
inline nlohmann::ordered_json string_length_dfa(size_t minimum,size_t maximum,size_t bytes) {
    using J=nlohmann::ordered_json;
    if(bytes>100000000 || bytes<2 || minimum>maximum || minimum>bytes-2)
        throw std::invalid_argument("String length has no completion within byte limit");
    bool saturated=maximum==SIZE_MAX;
    size_t cap=saturated?minimum:std::min(maximum,bytes-2);
    using State=std::pair<size_t,size_t>;
    std::map<State,size_t> index;
    std::vector<State> states;
    auto intern=[&](State state) {
        auto [it,inserted]=index.emplace(state,states.size());
        if(inserted) states.push_back(state);
        return it->second;
    };
    intern({0,0});
    J rows=J::array(),accepting=J::array();
    for(size_t q=0;q<states.size();++q) {
        auto [lexical,count]=states[q];
        std::vector<int64_t> row(256,-1);
        for(size_t c=0;c<256;++c) {
            auto next=StringDfa::step(lexical,static_cast<unsigned char>(c));
            if(next==StringDfa::absent) continue;
            size_t following=count;
            // Opening quote is not a character. Returning from an escape or
            // UTF-8 continuation, or consuming an ordinary ASCII byte, is one.
            if(next==1 && lexical!=0) {
                if(saturated) following=std::min(cap,count+1);
                else { if(count==cap) continue; following=count+1; }
            }
            if(next==2 && following<minimum) continue;
            row[c]=static_cast<int64_t>(intern({next,following}));
        }
        rows.push_back(row);
        accepting.push_back(lexical==2 && count>=minimum);
    }
    return J{{"transitions",rows},{"accepting",accepting}};
}
