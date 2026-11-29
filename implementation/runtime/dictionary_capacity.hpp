#pragma once
#include "distinct_capacity.hpp"

// Disjoint key domains have independent values. Count by minimum entry cost;
// update exclusions as keys are consumed, without enumerating keys or values.
struct DictionaryCapacity {
    static constexpr size_t absent=std::numeric_limits<size_t>::max()/4;
    size_t minimum_keys, maximum_keys;
    std::vector<size_t> value_costs, remaining;
    explicit DictionaryCapacity(const nlohmann::ordered_json& plan) {
        const auto& counts=plan.at("property_counts");
        for(const auto* key:{"minimum","maximum","saturation"})
            if(!counts.at(key).is_number_integer() || counts.at(key).get<int64_t>()<0)
                throw std::invalid_argument("Invalid dictionary count metadata");
        minimum_keys=counts.at("minimum").get<size_t>();maximum_keys=counts.at("maximum").get<size_t>();
        size_t saturation=counts.at("saturation").get<size_t>();
        if(minimum_keys>maximum_keys || maximum_keys>50000000 || saturation!=std::max(size_t(2),2*maximum_keys))
            throw std::invalid_argument("Invalid dictionary count bounds");
        const auto& domains=plan.at("domains");const auto& capacities=counts.at("capacities");
        if(!capacities.is_array() || capacities.size()!=domains.size())
            throw std::invalid_argument("Dictionary capacities do not match domains");
        for(size_t i=0;i<domains.size();++i) {
            TableDfa language(domains[i]);
            DistinctCapacity capacity(language,capacities[i],saturation,true);
            size_t value_cost=domains[i].at("value").at("min_bytes").get<size_t>();
            if(value_cost>100000000) throw std::invalid_argument("Invalid dictionary value cost");
            value_costs.push_back(value_cost);
            remaining.resize(std::max(remaining.size(),capacity.counts.size()+1+value_cost),0);
            for(size_t length=0;length<capacity.counts.size();++length) {
                auto& count=remaining[length+1+value_cost];
                count=std::min(saturation,count+capacity.counts[length]);
            }
        }
        const auto required=plan.value("required_keys",nlohmann::ordered_json::array());
        if(required.size()>minimum_keys) throw std::invalid_argument("Count minimum omits required keys");
        for(const auto& entry:required) use(entry.at("domain").get<size_t>(),
            nlohmann::ordered_json(entry.at("key").get<std::string>()).dump().size());
    }
    void use(size_t domain,size_t length) {
        size_t cost=length+1+value_costs.at(domain);
        if(cost>=remaining.size() || !remaining[cost]) throw std::invalid_argument("Invalid dictionary exclusion count");
        --remaining[cost];
    }
    size_t minimum(size_t needed) const {
        if(needed>maximum_keys) throw std::invalid_argument("Dictionary capacity query exceeds bounds");
        size_t total=0;
        for(size_t cost=0;cost<remaining.size() && needed;++cost) {
            size_t take=std::min(needed,remaining[cost]);
            if(take && cost>(absent-total)/take) return absent;
            total+=take*cost;needed-=take;
        }
        return needed?absent:total;
    }
};
