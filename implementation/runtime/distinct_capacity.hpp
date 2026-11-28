#pragma once
#include "table_dfa.hpp"
#include <limits>

struct DistinctCapacity {
    std::vector<size_t> counts;
    size_t saturation;
    DistinctCapacity(const TableDfa& dfa,const nlohmann::ordered_json& supplied,size_t cap,bool bounded=false):saturation(cap) {
        if(cap<2 || cap>100000000 || !supplied.is_array() || supplied.empty() || supplied.size()>100000000)
            throw std::invalid_argument("Invalid distinct capacity limits");
        auto add=[&](size_t a,size_t b){return b>=cap-a?cap:a+b;};
        std::vector<size_t> current(dfa.transitions.size(),0);current[0]=1;
        for(size_t length=0;length<supplied.size();++length) {
            size_t count=0;std::vector<size_t> next(current.size(),0);
            for(size_t q=0;q<current.size();++q) if(current[q]) {
                if(dfa.accepting[q]) count=add(count,current[q]);
                for(int target:dfa.transitions[q]) if(target>=0 && dfa.distance[target]>=0)
                    next[target]=add(next[target],current[q]);
            }
            if(!supplied[length].is_number_integer() || supplied[length].get<int64_t>()<0 || supplied[length].get<size_t>()!=count)
                throw std::invalid_argument("Incorrect distinct capacity histogram");
            counts.push_back(count);current=std::move(next);
        }
        if(!bounded && std::any_of(current.begin(),current.end(),[](size_t n){return n!=0;}))
            throw std::invalid_argument("Capacity histogram truncates live words");
    }
    size_t minimum(const std::vector<size_t>& used,size_t needed) const {
        constexpr auto absent=std::numeric_limits<size_t>::max()/4;
        size_t cost=0;
        if(needed>saturation/2 || used.size()!=counts.size()) throw std::invalid_argument("Invalid capacity query");
        for(size_t length=0;length<counts.size();++length) {
            if(used[length]>counts[length]) throw std::invalid_argument("Invalid used-value histogram");
            size_t take=std::min(needed,counts[length]-used[length]);
            if(take && length>(absent-cost)/take) return absent;
            cost+=take*length;needed-=take;
        }
        return needed?absent:cost;
    }
};
