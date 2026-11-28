#pragma once
#include "distinct_capacity.hpp"
#include <memory>
#include <unordered_set>

// Loaded and verified before model work. Groups have disjoint canonical wires.
struct DistinctPartition {
    const nlohmann::ordered_json& item;
    TableDfa dfa;
    DistinctCapacity capacity;
    std::vector<size_t> used;
    std::vector<std::string> excluded;
    explicit DistinctPartition(const nlohmann::ordered_json& spec)
        : item(spec.at("item")), dfa(item),
          capacity(dfa,spec.at("capacity_by_length"),spec.at("saturation").get<size_t>(),true),
          used(capacity.counts.size(),0) {}
    static constexpr size_t absent=std::numeric_limits<size_t>::max()/4;
    static size_t minimum(const std::unique_ptr<DistinctPartition>& group,size_t count) {
        return group?group->capacity.minimum(group->used,count):(count?absent:0);
    }
    static std::vector<size_t> prefixes(const std::unique_ptr<DistinctPartition>& group,size_t maximum) {
        std::vector<size_t> result{0};
        if(group) for(size_t length=0;length<group->capacity.counts.size();++length) {
            size_t take=std::min(group->capacity.counts[length],maximum-(result.size()-1));
            for(size_t i=0;i<take;++i) result.push_back(result.back()+length);
        }
        return result;
    }
};
inline bool distinct_domains_overlap(const TableDfa& a,const TableDfa& b) {
    std::unordered_set<uint64_t> seen;
    std::queue<std::pair<size_t,size_t>> pending;
    auto add=[&](size_t x,size_t y) {
        uint64_t key=(static_cast<uint64_t>(x)<<32)|y;
        if(seen.insert(key).second) pending.push({x,y});
    };
    add(0,0);
    while(!pending.empty()) {
        auto [x,y]=pending.front();pending.pop();
        if(a.accepting[x] && b.accepting[y]) return true;
        for(size_t c=0;c<256;++c) if(a.transitions[x][c]>=0 && b.transitions[y][c]>=0)
            add(a.transitions[x][c],b.transitions[y][c]);
    }
    return false;
}
inline std::vector<int64_t> distinct_matching_costs(const std::vector<size_t>& matching,
        const std::vector<size_t>& other,size_t maximum,size_t low,size_t high) {
    std::vector<int64_t> result(maximum+1,-1);
    size_t m=low,u=0,limit=std::min(high,matching.size()-1);
    if(m>limit || m>maximum) return result;
    while(true) {
        size_t count=m+u;result[count]=2+(count?count-1:0)+matching[m]+other[u];
        if(count==maximum) break;
        bool more_m=m<limit,more_u=u+1<other.size();
        if(!more_m && !more_u) break;
        if(more_m && (!more_u || matching[m+1]-matching[m]<=other[u+1]-other[u])) ++m;
        else ++u;
    }
    return result;
}
