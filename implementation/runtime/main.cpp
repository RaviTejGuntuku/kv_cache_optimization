#include <nlohmann/json.hpp>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "raw_json.hpp"
#include "number.hpp"
#include "string_prefix.hpp"
#include "table_dfa.hpp"
#include "distinct_capacity.hpp"
#include "dictionary_capacity.hpp"
#include <optional>
#include "distinct_matching.hpp"
#include "fresh_string.hpp"
#include "string_length_dfa.hpp"
#include "stream_frontier.hpp"
#include "local_answer.hpp"
#include "fieldwise_record.hpp"
using J = nlohmann::ordered_json;
struct Stop { J response; };
J local_mask_response(const std::vector<bool>& allowed,bool can_finish,const J& command) {
    J response={{"status","stream_mask"},{"can_finish",can_finish}};
    if(command.value("mask_encoding",std::string{})=="bitset_hex_lsb") {
        static constexpr char hex[]="0123456789abcdef";
        std::string packed;packed.reserve(2*((allowed.size()+7)/8));
        for(size_t offset=0;offset<allowed.size();offset+=8) {
            unsigned char byte=0;
            for(size_t bit=0;bit<8 && offset+bit<allowed.size();++bit)
                if(allowed[offset+bit]) byte|=1u<<bit;
            packed+=hex[byte>>4];packed+=hex[byte&15];
        }
        response["allowed_bitset_hex"]=packed;
        response["vocabulary_size"]=allowed.size();
    } else response["allowed"]=allowed;
    return response;
}
void error(const std::string& code, const std::string& detail) {
    throw Stop{J{{"status","error"},{"code",code},{"message",detail}}};
}
// The stream value is already valid JSON. Remove only framing whitespace,
// retaining exact number lexemes and every byte inside quoted strings.
std::string compact_stream_response_value(const std::string& wire) {
    std::string out;out.reserve(wire.size());
    bool quoted=false,escaped=false;
    for(char c:wire) {
        if(quoted) {
            out+=c;
            if(escaped) escaped=false;
            else if(c=='\\') escaped=true;
            else if(c=='"') quoted=false;
        } else if(c=='"') {quoted=true;out+=c;}
        else if(c!=' ' && c!='\t' && c!='\n' && c!='\r') out+=c;
    }
    return out;
}
size_t cost(const J& v) { return v.dump().size(); }
std::string pointer(const std::string& name) {
    std::string out;
    for(char c:name) out += c=='~'?"~0":c=='/'?"~1":std::string(1,c);
    return out;
}
// Cost to finish a closed record from (next slot, emitted count).
// Compile-time metadata is independently recomputed once when loading a plan.
J object_count_costs(const J& slots,size_t minimum,size_t maximum) {
    size_t count=slots.size();
    std::vector<std::vector<int64_t>> costs(count+1,std::vector<int64_t>(count+1,-1));
    for(size_t emitted=minimum;emitted<=maximum;++emitted) costs[count][emitted]=0;
    for(size_t i=count;i-->0;) {
        const auto& slot=slots[i];
        int64_t field_cost=static_cast<int64_t>(cost(slot.at("name"))+1+slot.at("plan").at("min_bytes").get<size_t>());
        for(size_t emitted=0;emitted<=count;++emitted) {
            auto omit=slot.at("required").get<bool>()?-1:costs[i+1][emitted];
            int64_t include=-1;
            if(emitted<maximum && costs[i+1][emitted+1]>=0)
                include=field_cost+(emitted?1:0)+costs[i+1][emitted+1];
            costs[i][emitted]=omit<0?include:(include<0?omit:std::min(omit,include));
        }
    }
    return costs;
}
struct UniquePrefixes {
    std::vector<size_t> matching{0},other{0},rank;
    UniquePrefixes(const std::vector<J>& values,const std::vector<bool>& matches) {
        for(size_t i=0;i<values.size();++i) {
            auto& group=matches[i]?matching:other;
            rank.push_back(group.size()-1);group.push_back(group.back()+cost(values[i]));
        }
    }
};
std::vector<int64_t> unique_count_costs(const UniquePrefixes& prefixes,size_t maximum,size_t low,size_t high) {
    std::vector<int64_t> result(maximum+1,-1);
    size_t m=prefixes.matching.size()-1,u=prefixes.other.size()-1;
    for(size_t n=0;n<=maximum;++n) {
        size_t first=std::max(low,n>u?n-u:0),last=std::min({high,n,m});
        if(first>last) continue;
        size_t best=SIZE_MAX;
        for(size_t k=first;k<=last;++k) best=std::min(best,2+(n?n-1:0)+prefixes.matching[k]+prefixes.other[n-k]);
        result[n]=static_cast<int64_t>(best);
    }
    return result;
}
// Repetition makes each partition's cheapest suffix a multiplication, not a
// search. No whole-array assignments are enumerated at compilation or runtime.
struct MatchingCosts {
    static constexpr size_t absent=100000001;
    size_t matching=absent,other=absent;
    MatchingCosts(const J& p) {
        if(p.at("op")=="partitioned_array") {
            if(!p.at("matching_item").is_null()) matching=p.at("matching_item").at("min_bytes").get<size_t>();
            if(!p.at("other_item").is_null()) other=p.at("other_item").at("min_bytes").get<size_t>();
            return;
        }
        const auto& values=p.at("values");const auto& matches=p.at("matching");
        if(!values.is_array() || values.empty() || !matches.is_array() || matches.size()!=values.size())
            error("INVALID_ARTIFACT","Invalid matching domain");
        for(size_t i=0;i<values.size();++i) {
            const auto& v=values[i];
            if(!(v.is_string()||v.is_boolean()||v.is_null()) || !matches[i].is_boolean())
                error("INVALID_ARTIFACT","Invalid matching literal");
            auto& c=matches[i].get<bool>()?matching:other;c=std::min(c,cost(v));
        }
    }
    size_t suffix(size_t n,size_t k) const {
        if(k>n || (k && matching==absent) || (n>k && other==absent)) return absent;
        if((k && k>absent/matching) || (n>k && n-k>absent/other)) return absent;
        return std::min(absent,k*matching+(n-k)*other);
    }
    std::pair<size_t,size_t> interval(const J& p,size_t n) const {
        size_t lo=p.at("min_contains").get<size_t>();
        size_t hi=p.at("max_contains").is_null()?n:std::min(n,p.at("max_contains").get<size_t>());
        if(other==absent) lo=std::max(lo,n);
        if(matching==absent) hi=0;
        return {lo,hi};
    }
    size_t minimum(const J& p,size_t n) const {
        auto [lo,hi]=interval(p,n);
        if(lo>hi) return absent;
        return std::min(absent,2+(n?n-1:0)+suffix(n,matching<other?hi:lo));
    }
};
size_t tuple_cost(const J& plan,size_t count) {
    size_t cost=2+(count?count-1:0);
    const auto& prefix=plan.at("prefix");
    size_t used=std::min(count,prefix.size());
    for(size_t i=0;i<used;++i) cost+=prefix[i].at("min_bytes").get<size_t>();
    if(count>used) cost+=(count-used)*plan.at("tail").at("min_bytes").get<size_t>();
    return cost;
}

// Recompute structural costs at load time rather than trust supplied metadata.
size_t check_plan(const J& p,const std::vector<size_t>& procedure_costs={}) {
    auto check=[&](const J& child) { return check_plan(child,procedure_costs); };
    size_t n=0;
    if(p.at("op")=="call") {
        const auto& index=p.at("procedure");
        if(!index.is_number_integer() || index.get<int64_t>()<0 || index.get<uint64_t>()>=procedure_costs.size())
            error("INVALID_ARTIFACT","Procedure calls must target an earlier verified body");
        n=procedure_costs[index.get<size_t>()];
    } else if(p.at("op")=="literal_choices") {
        const auto& wires=p.at("wires");
        if(!wires.is_array() || wires.empty()) error("INVALID_ARTIFACT","Empty literal domain");
        n=SIZE_MAX;
        for(const auto& value:wires) {
            auto wire=value.get<std::string>();
            if(parse_raw_json(wire).compact!=wire) error("INVALID_ARTIFACT","Noncompact literal wire");
            n=std::min(n,wire.size());
        }
    } else if(p.at("op")=="finite") {
        const auto& vs=p.at("values");
        if(!vs.is_array() || vs.empty()) error("INVALID_ARTIFACT","Empty domain");
        n=SIZE_MAX;
        for(const auto& v:vs) {
            if(!(v.is_string()||v.is_boolean()||v.is_null())) error("INVALID_ARTIFACT","Unsupported literal");
            n=std::min(n,cost(v));
        }
    } else if(p.at("op")=="distinct_array") {
        if(p.at("item").at("op")!="canonical_dfa") error("INVALID_ARTIFACT","Unsupported distinct item domain");
        check(p.at("item"));TableDfa dfa(p.at("item"));
        auto lo=p.at("min_items").get<int64_t>(),hi=p.at("max_items").get<int64_t>();
        auto saturation=p.at("saturation").get<int64_t>();
        if(lo<0 || hi<lo || saturation<2 || hi>saturation/2) error("INVALID_ARTIFACT","Invalid distinct array bounds");
        if(p.at("capacity_by_length").size()!=p.at("item").at("max_bytes").get<size_t>()+1)
            error("INVALID_ARTIFACT","Capacity does not cover the declared item byte limit");
        DistinctCapacity capacity(dfa,p.at("capacity_by_length"),static_cast<size_t>(saturation),true);
        if(!p.at("cost_by_count").is_array() || p.at("cost_by_count").size()!=static_cast<size_t>(hi)+1)
            error("INVALID_ARTIFACT","Invalid distinct array costs");
        std::vector<size_t> used(capacity.counts.size(),0);
        for(size_t count=0;count<=static_cast<size_t>(hi);++count) {
            size_t expected=2+(count?count-1:0)+capacity.minimum(used,count);
            if(!p.at("cost_by_count")[count].is_number_integer() || p.at("cost_by_count")[count].get<int64_t>()<0 ||
                p.at("cost_by_count")[count].get<size_t>()!=expected) error("INVALID_ARTIFACT","Incorrect distinct array cost");
        }
        n=p.at("cost_by_count")[lo].get<size_t>();
    } else if(p.at("op")=="distinct_matching_array") {
        auto lo=p.at("min_items").get<int64_t>(),hi=p.at("max_items").get<int64_t>();
        auto low=p.at("min_contains").get<int64_t>(),high=p.at("max_contains").get<int64_t>();
        if(lo<0 || hi<lo || low<0 || high<low || lo<low)
            error("INVALID_ARTIFACT","Invalid distinct matching bounds");
        if(!p.at("matching_schema").is_object() && !p.at("matching_schema").is_boolean())
            error("INVALID_ARTIFACT","Invalid matching predicate metadata");
        auto load=[&](const char* name) -> std::unique_ptr<DistinctPartition> {
            const auto& domain=p.at(name);if(domain.is_null()) return nullptr;
            if(domain.at("op")!="distinct_array" || domain.at("min_items")!=0)
                error("INVALID_ARTIFACT","Invalid distinct partition");
            check(domain);
            if(static_cast<size_t>(hi)>domain.at("saturation").get<size_t>()/2)
                error("INVALID_ARTIFACT","Insufficient partition saturation");
            return std::make_unique<DistinctPartition>(domain);
        };
        auto matching=load("matching_domain"),other=load("other_domain");
        if(matching && other && distinct_domains_overlap(matching->dfa,other->dfa))
            error("INVALID_ARTIFACT","Distinct partitions overlap");
        auto costs=distinct_matching_costs(DistinctPartition::prefixes(matching,hi),
            DistinctPartition::prefixes(other,hi),hi,low,high);
        if(J(costs)!=p.at("cost_by_count")) error("INVALID_ARTIFACT","Incorrect distinct matching costs");
        for(size_t i=lo;i<costs.size();++i) if(costs[i]<0) error("INVALID_ARTIFACT","Infeasible distinct matching count");
        n=static_cast<size_t>(costs[lo]);
    } else if(p.at("op")=="unique_array") {
        const auto& vs=p.at("values");
        auto lo=p.at("min_items").get<int64_t>(), hi=p.at("max_items").get<int64_t>();
        if(!vs.is_array() || lo<0 || hi<lo || static_cast<size_t>(hi)>vs.size()) error("INVALID_ARTIFACT","Invalid unique array bounds");
        std::vector<J> seen;size_t previous=0;n=2+(lo?static_cast<size_t>(lo)-1:0);
        for(size_t i=0;i<vs.size();++i) {
            const auto& v=vs[i];
            if(!(v.is_string()||v.is_boolean()||v.is_null()) || cost(v)<previous || std::find(seen.begin(),seen.end(),v)!=seen.end())
                error("INVALID_ARTIFACT","Unique domain must be distinct, scalar, and cost sorted");
            seen.push_back(v);previous=cost(v);
        }
        if(!p.at("matching").is_array() || p.at("matching").size()!=vs.size()) error("INVALID_ARTIFACT","Missing match partition");
        for(const auto& m:p.at("matching")) if(!m.is_boolean()) error("INVALID_ARTIFACT","Invalid match partition");
        auto low=p.at("min_contains").get<int64_t>(),high=p.at("max_contains").get<int64_t>();
        if(low<0 || high<low || lo<low) error("INVALID_ARTIFACT","Invalid matching bounds");
        UniquePrefixes prefixes(seen,p.at("matching").get<std::vector<bool>>());
        auto costs=unique_count_costs(prefixes,static_cast<size_t>(hi),static_cast<size_t>(low),static_cast<size_t>(high));
        if(J(costs)!=p.at("cost_by_count") || costs[lo]<0) error("INVALID_ARTIFACT","Incorrect matching costs");
        for(size_t i=static_cast<size_t>(lo);i<costs.size();++i) if(costs[i]<0) error("INVALID_ARTIFACT","Infeasible array count");
        n=static_cast<size_t>(costs[lo]);
    } else if(p.at("op")=="matching_array" || p.at("op")=="partitioned_array") {
        if(p.at("op")=="partitioned_array") {
            if(!p.at("matching_item").is_null()) check(p.at("matching_item"));
            if(!p.at("other_item").is_null()) check(p.at("other_item"));
            if(!p.at("matching_field").is_null() && !p.at("matching_field").is_string())
                error("INVALID_ARTIFACT","Invalid matching field");
            if(!p.at("matching_schema").is_null() && !p.at("matching_schema").is_object()
               && !p.at("matching_schema").is_boolean())
                error("INVALID_ARTIFACT","Invalid matching schema metadata");
            if(!p.at("matching_values").is_array()) error("INVALID_ARTIFACT","Invalid matching values");
            for(const auto& value:p.at("matching_values"))
                if(!value.is_string()) error("INVALID_ARTIFACT","Expected string matching values");
        }
        auto lo=p.at("min_items").get<int64_t>(), low=p.at("min_contains").get<int64_t>();
        if(lo<0 || low<0 || low>lo ||
           (!p.at("max_items").is_null() && p.at("max_items").get<int64_t>()<lo) ||
           (!p.at("max_contains").is_null() && p.at("max_contains").get<int64_t>()<low))
            error("INVALID_ARTIFACT","Invalid matching bounds");
        MatchingCosts costs(p);n=costs.minimum(p,static_cast<size_t>(lo));
        if(n==MatchingCosts::absent) error("INVALID_ARTIFACT","Infeasible matching array");
    } else if(p.at("op")=="tuple") {
        auto lo=p.at("min_items").get<int64_t>(),hi=p.at("max_items").get<int64_t>();
        if(lo<0 || hi<lo || !p.at("prefix").is_array())
            error("INVALID_ARTIFACT","Invalid tuple bounds");
        for(const auto& child:p.at("prefix")) check(child);
        if(p.at("tail").is_null()) {
            if(static_cast<size_t>(hi)>p.at("prefix").size()) error("INVALID_ARTIFACT","Tuple tail is absent");
        } else check(p.at("tail"));
        n=tuple_cost(p,static_cast<size_t>(lo));
    } else if(p.at("op")=="array") {
        auto lo=p.at("min_items").get<int64_t>();
        if(lo<0) error("INVALID_ARTIFACT","Invalid array minimum");
        if(!p.at("max_items").is_null() && p.at("max_items").get<int64_t>()<lo)
            error("INVALID_ARTIFACT","Invalid array maximum");
        if(p.at("item").is_null()) {
            if(lo!=0 || p.at("max_items")!=0) error("INVALID_ARTIFACT","Absent item requires empty array");
            n=2;
        } else {
            auto m=check(p.at("item"));
            n=lo==0?2:1+static_cast<size_t>(lo)*(m+1);
        }
    } else if(p.at("op")=="dictionary") {
        if(!p.at("domains").is_array()) error("INVALID_ARTIFACT","Invalid dictionary domains");
        for(const auto& domain:p.at("domains")) {
            TableDfa key(domain);
            if(domain.at("min_key_bytes")!=key.distance[0]) error("INVALID_ARTIFACT","Incorrect key minimum");
            domain.at("pattern").get<std::string>();domain.at("value_schema_json").get<std::string>();check(domain.at("value"));
        }
        n=2;
        std::vector<std::string> required_names;
        const auto required=p.value("required_keys",J::array());
        if(!required.is_array()) error("INVALID_ARTIFACT","Invalid required dictionary keys");
        for(const auto& entry:required) {
            auto name=entry.at("key").get<std::string>();
            if(!entry.at("domain").is_number_integer() || entry.at("domain").get<int64_t>()<0
               || entry.at("domain").get<size_t>()>=p.at("domains").size()) error("INVALID_ARTIFACT","Invalid required key domain");
            const auto& domain=p.at("domains").at(entry.at("domain").get<size_t>());
            TableDfa language(domain);auto wire=J(name).dump();
            if(!language.accepts(wire) || std::find(required_names.begin(),required_names.end(),name)!=required_names.end())
                error("INVALID_ARTIFACT","Invalid or duplicate required dictionary key");
            n+=wire.size()+1+domain.at("value").at("min_bytes").get<size_t>()+(required_names.empty()?0:1);
            required_names.push_back(name);
        }
        if(p.contains("property_counts") && !p.at("property_counts").is_null()) {
            DictionaryCapacity capacity(p);
            size_t needed=capacity.minimum_keys-required.size();
            auto suffix=capacity.minimum(needed);
            if(suffix==DictionaryCapacity::absent) error("INVALID_ARTIFACT","Insufficient dictionary key capacity");
            n+=suffix+needed-(required.empty() && needed?1:0);
        }
    } else if(p.at("op")=="json") {
        n=1;
    } else if(p.at("op")=="canonical_dfa") {
        auto shape=p.at("shape").get<std::string>();
        if(shape!="number" && shape!="integer" && shape!="string" && shape!="object" && shape!="json") error("INVALID_ARTIFACT","Invalid canonical shape");
        p.at("schema_json").get<std::string>();
        TableDfa dfa(p);n=static_cast<size_t>(dfa.distance[0]);
        auto maximum=p.at("max_bytes").get<int64_t>();
        if(maximum<0 || static_cast<size_t>(maximum)<n) error("INVALID_ARTIFACT","Invalid canonical byte limit");
    } else if(p.at("op")=="number_dfa") {
        p.at("integer").get<bool>();p.at("constraints_json").get<std::string>();
        TableDfa dfa(p);n=static_cast<size_t>(dfa.distance[0]);
    } else if(p.at("op")=="number") {
        p.at("integer").get<bool>(); n=1;
    } else if(p.at("op")=="string_dfa") {
        TableDfa dfa(p);n=static_cast<size_t>(dfa.distance[0]);
    } else if(p.at("op")=="string") {
        auto lo=p.at("min_chars").get<int64_t>();
        if(lo<0) error("INVALID_ARTIFACT","Invalid string minimum");
        if(!p.at("max_chars").is_null() && p.at("max_chars").get<int64_t>()<lo) error("INVALID_ARTIFACT","Invalid string maximum");
        n=static_cast<size_t>(lo)+2;
    } else if(p.at("op")=="union") {
        if(!p.at("branches").is_array() || p.at("branches").empty()) error("INVALID_ARTIFACT","Empty union");
        n=SIZE_MAX;
        for(const auto& b:p.at("branches")) { b.at("option"); n=std::min(n,check(b.at("plan"))); }
    } else if(p.at("op")=="dispatch") {
        p.at("controller").get<std::string>();
        if(!p.at("branches").is_array() || p.at("branches").empty()) error("INVALID_ARTIFACT","Empty dispatch");
        n=SIZE_MAX;
        for(const auto& b:p.at("branches")) {
            b.at("option");
            if(b.at("present").get<bool>()) parse_raw_json(b.at("value_wire").get<std::string>());
            else if(!b.at("value_wire").is_null()) error("INVALID_ARTIFACT","Absent controller has a value");
            n=std::min(n,check(b.at("plan")));
        }
    } else if(p.at("op")=="object_merge") {
        const auto& parts=p.at("parts");
        if(!parts.is_array() || parts.empty()) error("INVALID_ARTIFACT","Empty object partition");
        std::set<std::string> all_keys;size_t open_parts=0;
        for(const auto& part:parts) {
            if(!part.at("owned_keys").is_array()) error("INVALID_ARTIFACT","Invalid partition keys");
            for(const auto& key:part.at("owned_keys"))
                if(!all_keys.insert(key.get<std::string>()).second)
                    error("INVALID_ARTIFACT","Overlapping object partitions");
            if(part.at("open").get<bool>()) ++open_parts;
        }
        if(open_parts>1) error("INVALID_ARTIFACT","Multiple open object partitions");
        n=2;size_t nonempty=0;
        for(const auto& part:parts) {
            std::set<std::string> owned;
            for(const auto& key:part.at("owned_keys")) owned.insert(key.get<std::string>());
            const bool open=part.at("open").get<bool>();
            std::function<void(const J&)> verify=[&](const J& body) {
                if(body.at("op")=="dispatch" || body.at("op")=="union") {
                    for(const auto& branch:body.at("branches")) verify(branch.at("plan"));
                } else if(body.at("op")=="object") {
                    for(const auto& slot:body.at("slots"))
                        if(!owned.count(slot.at("name").get<std::string>()))
                            error("INVALID_ARTIFACT","Object partition emits an unowned field");
                    if(body.at("open").get<bool>()) {
                        if(!open) error("INVALID_ARTIFACT","Closed partition has additional fields");
                        std::set<std::string> blocked;
                        for(const auto& key:body.at("declared_keys")) blocked.insert(key.get<std::string>());
                        for(const auto& key:all_keys)
                            if(!owned.count(key) && !blocked.count(key))
                                error("INVALID_ARTIFACT","Open partition can emit another partition's key");
                    }
                } else error("INVALID_ARTIFACT","Object partition is not an object procedure");
            };
            auto cost=check(part.at("plan"));verify(part.at("plan"));
            if(cost<2) error("INVALID_ARTIFACT","Invalid object partition cost");
            if(cost>2) {n+=cost-2;if(nonempty++) ++n;}
        }
    } else if(p.at("op")=="object" || p.at("op")=="counted_object") {
        if(!p.at("slots").is_array()) error("INVALID_ARTIFACT","Slots must be an array");
        if(p.at("open").get<bool>()) check(p.at("additional_value"));
        if(!p.at("declared_keys").is_array()) error("INVALID_ARTIFACT","Declared keys must be an array");
        for(const auto& key:p.at("declared_keys")) if(!key.is_string()) error("INVALID_ARTIFACT","Invalid declared key");
        for(size_t i=0;i<p.at("slots").size();++i) {
            const auto& slot=p.at("slots")[i];
            if(slot.contains("requires")) {
                if(!slot["requires"].is_array() || std::find(slot["requires"].begin(),slot["requires"].end(),J(i))==slot["requires"].end())
                    error("INVALID_ARTIFACT","Missing dependency self closure");
                for(const auto& edge:slot["requires"]) {
                    if(!edge.is_number_integer() || edge.get<int64_t>()<0 || edge.get<size_t>()>=p.at("slots").size())
                        error("INVALID_ARTIFACT","Invalid dependency edge");
                    const auto& target=p.at("slots")[edge.get<size_t>()];
                    if(slot.at("required").get<bool>() && !target.at("required").get<bool>()) error("INVALID_ARTIFACT","Required dependencies not closed");
                    if(!target.contains("requires")) error("INVALID_ARTIFACT","Missing dependency closure");
                    for(const auto& transitive:target["requires"]) if(std::find(slot["requires"].begin(),slot["requires"].end(),transitive)==slot["requires"].end())
                        error("INVALID_ARTIFACT","Dependencies not transitively closed");
                }
            }
        }
        n=2; size_t count=0; std::vector<std::string> keys;
        for(const auto& s:p.at("slots")) {
            auto key=s.at("name").get<std::string>();
            if(std::find(keys.begin(),keys.end(),key)!=keys.end()) error("INVALID_ARTIFACT","Duplicate slot");
            keys.push_back(key);
            size_t c=check(s.at("plan"));
            if(s.at("required").get<bool>()) { n+=cost(key)+1+c+(count?1:0); ++count; }
        }
        if(p.at("op")=="counted_object") {
            if(p.at("open").get<bool>()) error("INVALID_ARTIFACT","Counted record must be closed");
            auto lo=p.at("min_properties").get<int64_t>(),hi=p.at("max_properties").get<int64_t>();
            if(lo<0 || hi<lo || static_cast<size_t>(hi)>p.at("slots").size())
                error("INVALID_ARTIFACT","Invalid property count bounds");
            for(const auto& slot:p.at("slots")) if(slot.contains("requires"))
                error("INVALID_ARTIFACT","Counted dependency plan is unsupported");
            auto expected=object_count_costs(p.at("slots"),lo,hi);
            if(expected!=p.at("completion_costs") || expected[0][0].get<int64_t>()<0)
                error("INVALID_ARTIFACT","Incorrect property completion costs");
            n=2+expected[0][0].get<size_t>();
        }
    } else error("INVALID_ARTIFACT","Unknown operation");
    if(!p.at("min_bytes").is_number_integer() || p.at("min_bytes").get<int64_t>()<0 || p.at("min_bytes").get<size_t>()!=n)
        error("INVALID_ARTIFACT","Incorrect minimum cost");
    return n;
}
// Fixed constructors are initialized once, outside recursive execution frames.
const J& unconstrained_plans() {
    static const J plans=J::array({
        J{{"op","number"},{"integer",false},{"min_bytes",1}},
        J{{"op","string"},{"min_chars",0},{"max_chars",nullptr},{"min_bytes",2}},
        J{{"op","finite"},{"values",J::array({false,true})},{"min_bytes",4}},
        J{{"op","finite"},{"values",J::array({nullptr})},{"min_bytes",4}},
        J{{"op","array"},{"min_items",0},{"max_items",nullptr},
            {"item",J{{"op","json"},{"min_bytes",1}}},{"min_bytes",2}},
        J{{"op","object"},{"slots",J::array()},{"open",true},
            {"declared_keys",J::array()},{"additional_value",J{{"op","json"},{"min_bytes",1}}},{"min_bytes",2}}
    });
    return plans;
}
struct Executor {
    J answers; size_t used=0; J committed=J::object(); J unconstrained_number=J::object();
    J procedures=J::array();
    J selected_contains=J::object();
    bool interactive=false, expose_prefix=false, semantic=false;
    LocalAnswers local_answers{};
    size_t max_hole_tokens=SIZE_MAX;
    J hole_token_limits=J::object();
    std::string json_prefix{};
    bool object_fragment=false, leading_comma=false;
    struct PrefixScope {
        Executor& executor;
        std::string prefix;
        bool fragment, comma;
        ~PrefixScope() {
            executor.json_prefix=std::move(prefix);
            executor.object_fragment=fragment;executor.leading_comma=comma;
        }
    };
    static constexpr size_t max_unconstrained_nesting=128;
    J answer(J request) {
        auto path=request.at("path").get<std::string>();
        if(selected_contains.contains(path))
            request["selected_contains_constraint"]=selected_contains.at(path);
        request["status"]="need_input"; request["answer_index"]=used; request["committed"]=committed;
        if(expose_prefix) request["json_prefix"]=json_prefix;
        J a;
        if(interactive) {
            std::cout<<request.dump()<<'\n'<<std::flush;
            std::string line;
            if(!std::getline(std::cin,line)) error("INPUT_ERROR","Answer stream closed before completion");
            try { a=J::parse(line); }
            catch(const J::parse_error&) { error("MODEL_OUTPUT_INVALID","Answer must be one JSON value per line"); }
            ++used;
        } else {
            if(used==answers.size()) throw Stop{request};
            a=answers.at(used++);
        }
        if(a.is_object() && a.contains("failure")) {
            const std::vector<std::string> codes={"EVIDENCE_MISSING","EVIDENCE_AMBIGUOUS","SOURCE_SCHEMA_CONFLICT","ANSWER_OUTSIDE_LIMITS","MODEL_REFUSED"};
            if(a.size()!=1 || !a["failure"].is_string()) error("MODEL_OUTPUT_INVALID","Malformed failure event");
            auto code=a["failure"].get<std::string>();
            if(std::find(codes.begin(),codes.end(),code)==codes.end()) error("MODEL_OUTPUT_INVALID","Unknown failure code");
            throw Stop{J{{"status","error"},{"code",code},{"path",request.at("path")},{"reported_by","hole_filler"}}};
        }
        return a;
    }
    std::optional<std::string> local_answer(const J& plan,size_t budget,const std::string& path,
                                            bool allow_missing=false,bool allow_value=true) {
        auto frontiers=local_answers.start(plan,budget,allow_value,allow_missing);
        const size_t hole_tokens=hole_token_limits.contains(path)?hole_token_limits.at(path).get<size_t>():max_hole_tokens;
        size_t remaining_tokens=hole_tokens;
        if(frontiers.empty()) error("INVARIANT_VIOLATION","No feasible local answer");
        auto complete=[&](){return std::any_of(frontiers.begin(),frontiers.end(),[](const auto& f){return f.complete();});};
        auto allowance=[&](){size_t n=0;for(const auto& f:frontiers) n=std::max(n,f.remaining_byte_allowance());return n;};
        if(hole_tokens!=SIZE_MAX && allowance()<SIZE_MAX) remaining_tokens=std::min(hole_tokens,allowance()+1);
        auto bound=[&]()->J {return local_answers.vocabulary && local_answers.vocabulary->byte_coverage()==256
            && allowance()<SIZE_MAX?J(allowance()+1):J(nullptr);};
        auto bytes=[](const J& values) {
            if(!values.is_array()) error("INVALID_REQUEST","Token bytes must be an array");
            std::vector<unsigned char> result;
            for(const auto& value:values) {
                if(!value.is_number_integer() || value.get<int64_t>()<0 || value.get<int64_t>()>255)
                    error("INVALID_REQUEST","Token byte outside 0..255");
                result.push_back(static_cast<unsigned char>(value.get<int>()));
            }
            return result;
        };
        std::vector<unsigned char> prefix;
        auto accept=[&](const std::vector<unsigned char>& token) {
            std::vector<StreamFrontier> next;
            for(auto f:frontiers) if(f.accept(token)) next.push_back(std::move(f));
            if(next.empty()) error("MODEL_OUTPUT_INVALID","Answer leaves the feasible local frontier");
            frontiers=std::move(next);prefix.insert(prefix.end(),token.begin(),token.end());
        };
        J request={{"status","need_input"},{"kind",allow_missing?"OPTIONAL_VALUE":local_answers.map(plan)?"MAP_VALUE":"LIST_VALUE"},
            {"path",path},{"answer_index",used},{"committed",committed},{"response_codec","json_value_text"},
            {"semantic_protocol","local-answer-v1"},{"local_frontier",true},
            {"allow_missing",allow_missing},{"allow_value",allow_value},
            {"value_max_bytes",budget},{"max_value_bytes",allowance()},
            {"schema_constraints",local_answers.describe(plan)}};
        if(local_answers.map(plan)) request["role"]="scalar_mapping";
        if(expose_prefix) request["json_prefix"]=json_prefix;
        if(interactive) std::cout<<request.dump()<<'\n'<<std::flush;
        while(true) {
            J command;
            if(interactive) {
                std::string line;if(!std::getline(std::cin,line)) error("INPUT_ERROR","Local answer stream closed");
                try {command=J::parse(line);} catch(const J::parse_error&) {error("MODEL_OUTPUT_INVALID","Invalid local answer command");}
            } else {
                if(used==answers.size()) throw Stop{request};command=answers.at(used);
            }
            if(command.is_object() && command.contains("failure")) {
                const std::vector<std::string> allowed={"EVIDENCE_MISSING","EVIDENCE_AMBIGUOUS","SOURCE_SCHEMA_CONFLICT","ANSWER_OUTSIDE_LIMITS","MODEL_REFUSED"};
                if(command.size()!=1 || !command["failure"].is_string() ||
                   std::find(allowed.begin(),allowed.end(),command["failure"].get<std::string>())==allowed.end())
                    error("MODEL_OUTPUT_INVALID","Unknown local failure event");
                throw Stop{J{{"status","error"},{"code",command["failure"]},{"path",path},{"reported_by","hole_filler"}}};
            }
            bool finish=false;
            if(command.is_string()) {
                if(max_hole_tokens!=SIZE_MAX) error("INVALID_REQUEST","Token-limited local answers require token events");
                if(!prefix.empty()) error("MODEL_OUTPUT_INVALID","Whole answer after partial token answer");
                const auto wire=command.get<std::string>();accept({wire.begin(),wire.end()});finish=true;
            } else if(command.is_object() && command.contains("op")) {
                const auto operation=command.at("op").get<std::string>();
                if(operation=="register_vocabulary") {
                    std::vector<std::vector<unsigned char>> vocabulary;
                    for(const auto& token:command.at("vocabulary")) vocabulary.push_back(bytes(token));
                    auto eos=command.value("eos_ids",std::vector<size_t>{});
                    if(command.contains("eos_id")) eos.push_back(command.at("eos_id").get<size_t>());
                    local_answers.vocabulary=std::make_unique<StreamVocabulary>(vocabulary,eos);
                    std::cout<<J{{"status","stream_vocabulary"},{"size",vocabulary.size()},
                        {"single_byte_coverage",local_answers.vocabulary->byte_coverage()},
                        {"completion_token_upper_bound",bound()}}.dump()<<'\n'<<std::flush;
                } else if(operation=="mask") {
                    std::vector<bool> mask;
                    if(command.contains("vocabulary")) {
                        if(max_hole_tokens!=SIZE_MAX) error("INVALID_REQUEST","Token-limited masks require registered vocabulary");
                        for(const auto& token:command.at("vocabulary")) {
                            const auto wire=bytes(token);bool allowed=false;
                            for(const auto& f:frontiers) allowed=allowed || f.accepts(wire);
                            mask.push_back(allowed);
                        }
                    } else {
                        if(!local_answers.vocabulary) error("INVALID_REQUEST","Register vocabulary before mask");
                        std::vector<bool> allowed(local_answers.vocabulary->size,false);
                        for(const auto& f:frontiers) {
                            const auto part=f.mask(*local_answers.vocabulary,remaining_tokens);
                            for(size_t i=0;i<part.size();++i) allowed[i]=allowed[i] || part[i];
                        }
                        mask=allowed;
                    }
                    auto response=local_mask_response(mask,complete() && remaining_tokens>0,command);
                    response["remaining_tokens"]=remaining_tokens;
                    response["completion_token_upper_bound"]=bound();
                    std::cout<<response.dump()<<'\n'<<std::flush;
                } else if(operation=="accept") {
                    const auto wire=bytes(command.at("bytes"));
                    if(max_hole_tokens!=SIZE_MAX) {
                        if(!local_answers.vocabulary || remaining_tokens<=1 || !command.contains("token_id") ||
                           !local_answers.vocabulary->matches(command.at("token_id").get<size_t>(),wire))
                            error("MODEL_OUTPUT_INVALID","Invalid or exhausted local token event");
                        bool feasible=false;
                        for(auto f:frontiers) if(f.accept(wire) && f.minimum_completion_bytes()<remaining_tokens-1) feasible=true;
                        if(!feasible) error("MODEL_OUTPUT_INVALID","Token leaves no certified token-budget completion");
                        --remaining_tokens;
                    }
                    accept(wire);size_t minimum=SIZE_MAX;
                    for(const auto& f:frontiers) minimum=std::min(minimum,f.minimum_completion_bytes());
                    std::cout<<J{{"status","need_local_input"},{"prefix_bytes",prefix},{"can_finish",complete()},
                        {"minimum_completion_bytes",minimum},{"completion_token_upper_bound",bound()}}.dump()<<'\n'<<std::flush;
                } else if(operation=="finish") finish=true;
                else error("INVALID_REQUEST","Unknown local answer operation");
            } else error("MODEL_OUTPUT_INVALID","Expected serialized local answer or command");
            if(finish) {
                if(!remaining_tokens) error("MODEL_OUTPUT_INCOMPLETE","Local EOS exceeds token budget");
                if(!complete()) error("MODEL_OUTPUT_INCOMPLETE","Local answer is incomplete");
                ++used;std::string wire(prefix.begin(),prefix.end());
                if(allow_missing && J::parse(wire)==J{{"missing",true}}) return std::nullopt;
                return wire;
            }
        }
    }
    void record_scalar(StreamFrontier& frontier,const std::string& path) {
        RecordScalar scalar;
        J request={{"status","need_input"},{"kind","VALUE"},{"path",path},
            {"answer_index",used},{"committed",committed},{"local_frontier",true},
            {"semantic_protocol","local-answer-v1"},{"schema_constraints",J::object()},
            {"max_value_bytes",frontier.remaining_byte_allowance()}};
        if(interactive) std::cout<<request.dump()<<'\n'<<std::flush;
        while(true) {
            J command;
            if(interactive) {
                std::string line;if(!std::getline(std::cin,line)) error("INPUT_ERROR","Scalar input closed");
                command=J::parse(line);
            } else {if(used==answers.size()) throw Stop{request};command=answers.at(used);}
            bool finish=false;
            if(command.is_string()) {
                auto wire=command.get<std::string>();
                if(!scalar.accept(frontier,{wire.begin(),wire.end()})) error("MODEL_OUTPUT_INVALID","Invalid record scalar");
                finish=true;
            } else if(command.is_object()) {
                const auto operation=command.value("op",std::string{});
                if(operation=="register_vocabulary") {
                    local_answers.vocabulary=std::make_unique<StreamVocabulary>(command.at("vocabulary").get<std::vector<std::vector<unsigned char>>>(),command.value("eos_ids",std::vector<size_t>{}));
                    std::cout<<J{{"status","stream_vocabulary"},{"single_byte_coverage",local_answers.vocabulary->byte_coverage()}}.dump()<<'\n'<<std::flush;
                } else if(operation=="mask") {
                    if(!local_answers.vocabulary) error("INVALID_REQUEST","Register vocabulary first");
                    std::cout<<local_mask_response(scalar.mask(frontier,*local_answers.vocabulary),
                        scalar.complete(frontier),command).dump()<<'\n'<<std::flush;
                } else if(operation=="accept") {
                    if(!scalar.accept(frontier,command.at("bytes").get<std::vector<unsigned char>>())) error("MODEL_OUTPUT_INVALID","Scalar leaves feasible array frontier");
                    std::cout<<J{{"status","need_local_input"},{"prefix_bytes",scalar.bytes()},{"can_finish",scalar.complete(frontier)}}.dump()<<'\n'<<std::flush;
                } else if(operation=="finish") finish=true;
                else error("INVALID_REQUEST","Unknown record scalar operation");
            } else error("MODEL_OUTPUT_INVALID","Expected scalar wire or stream command");
            if(finish) {
                if(!scalar.complete(frontier)) error("MODEL_OUTPUT_INCOMPLETE","Record scalar incomplete");
                ++used;return;
            }
        }
    }
    void record_value(StreamFrontier& f,const std::vector<std::string>& keys,const std::string& path) {
        const auto start=f.bytes().size();
        auto commit=[&](){auto bytes=f.bytes();committed[path]=J{{"serialized_json",std::string(bytes.begin()+start,bytes.end())}};};
        auto possible=[&](const std::string& s){return f.accepts({s.begin(),s.end()});};
        auto emit=[&](const std::string& s){if(!f.accept({s.begin(),s.end()})) error("INVARIANT_VIOLATION","Record structure leaves feasible frontier");};
        J types=J::array();std::vector<int> kinds;
        if(possible("{")){types.push_back("object");kinds.push_back(0);}
        if(possible("[")){types.push_back("array");kinds.push_back(1);}
        bool scalar=false;for(char c:std::string("\"-0123456789tfn")) scalar=scalar || possible(std::string(1,c));
        if(scalar){types.push_back("scalar value");kinds.push_back(2);}
        if(kinds.empty()) error("INVARIANT_VIOLATION","No feasible record value");
        int kind=kinds.size()==1?kinds[0]:kinds.at(choose(path,"CHOICE",types));
        if(kind==2) {record_scalar(f,path);commit();return;}
        if(kind==1) {
            emit("[");size_t index=0;
            while(true) {
                bool close=possible("]");std::string separator=index?",":"";
                bool more=false;for(char c:std::string("{[\"-0123456789tfn")) more=more || possible(separator+std::string(1,c));
                if(close && (!more || choose(path,"CHOICE",J::array({"finish array","add item"}))==0)) {emit("]");commit();return;}
                if(!more) error("INVARIANT_VIOLATION","No feasible nested array continuation");
                emit(separator);record_value(f,keys,path+"/"+std::to_string(index++));
            }
        }
        emit("{");size_t emitted=0;
        for(size_t i=0;i<keys.size();++i) {
            std::string separator=emitted?",":"";
            auto member=separator+J(keys[i]).dump()+":";
            if(!possible(member)) continue;
            bool omit=possible("}");
            for(size_t j=i+1;j<keys.size() && !omit;++j) omit=possible(separator+J(keys[j]).dump()+":");
            if(omit && choose(path+"/"+pointer(keys[i]),"PRESENCE",J::array({"omit","include"}))==0) continue;
            emit(member);record_value(f,keys,path+"/"+pointer(keys[i]));++emitted;
        }
        emit("}");commit();
    }

    std::string string_answer(J request) {
        if(expose_prefix) request["response_codec"]="json_value_text";
        J response=answer(request);
        if(!response.is_string()) error("MODEL_OUTPUT_INVALID","Expected a string value");
        if(!expose_prefix) return response.dump();
        auto wire=response.get<std::string>();
        try {
            if(!J::parse(wire).is_string()) error("MODEL_OUTPUT_INVALID","Expected serialized JSON string");
        } catch(const J::parse_error&) {
            error("MODEL_OUTPUT_INVALID","Invalid serialized JSON string");
        }
        return wire;
    }
    size_t choose(const std::string& path,const std::string& kind,const J& options,const J& details=J::object()) {
        if(options.empty()) error("INVARIANT_VIOLATION","No feasible continuation");
        if(options.size()==1) return 0;
        J request=details;request.update(J{{"path",path},{"kind",kind},{"options",options}});
        const auto response=answer(request);
        if(!response.is_number_integer() || response.get<int64_t>()<0 || response.get<uint64_t>()>=options.size())
            error("MODEL_OUTPUT_INVALID","Expected an available option index");
        return response.get<size_t>();
    }
    std::string run(const J& p,size_t budget,const std::string& path,size_t nesting=0,
                    bool fragment=false,bool comma=false) {
        PrefixScope scope{*this,json_prefix,object_fragment,leading_comma};
        object_fragment=fragment;leading_comma=comma;
        if(p.contains("completion_max_bytes")) {
            budget=std::min(budget,p.at("completion_max_bytes").get<size_t>());
            if(p.at("min_bytes").get<size_t>()>budget)
                error("INVARIANT_VIOLATION","Certified local allowance cannot fit the plan");
        }
        if(p.at("op")=="call") {
            const J* body=&p;
            // Pure call chains consume no JSON bytes; resolve them iteratively.
            // Load-time ordering proves that this loop terminates.
            do { body=&procedures.at(body->at("procedure").get<size_t>()); }
            while(body->at("op")=="call");
            if(body->at("min_bytes").get<size_t>()>budget)
                error("INVARIANT_VIOLATION","Procedure cannot fit remaining budget");
            return run(*body,budget,path,nesting,fragment,comma);
        }
        if(p.at("op")!="json") return run_plan(p,budget,path,nesting);
        const auto& plans=unconstrained_plans();
        static const J types=J::array({"number","string","boolean","null","array","object"});
        J options=J::array();std::vector<size_t> indices;
        size_t count=nesting<max_unconstrained_nesting?6:4;
        for(size_t i=0;i<count;++i) if(plans[i]["min_bytes"].get<size_t>()<=budget) {
            options.push_back(J{{"type",types[i]}});indices.push_back(i);
        }
        auto selected=indices.at(choose(path,"CHOICE",options,J{{"role","json_type"},
            {"max_unconstrained_nesting",max_unconstrained_nesting},{"unconstrained_nesting",nesting}}));
        committed[path+"/@type"]=types[selected];
        return run_plan(selected==0?unconstrained_number:plans[selected],budget,path,nesting+(selected>=4?1:0));
    }
    std::string run_plan(const J& p,size_t budget,const std::string& path,size_t nesting) {
        const std::string base=json_prefix;
        const std::string object_start=expose_prefix?base+(object_fragment?"":"{"):"";
        const bool initial_comma=leading_comma;
        auto object_position=[&](const std::string& body,const std::string& field="",bool field_start=false) {
            if(expose_prefix) json_prefix=object_start+((initial_comma && !body.empty())?",":"")+body+
                ((field.empty() && !field_start)?"":((!body.empty() || initial_comma)?",":"")+field);
        };
        auto array_position=[&](const std::string& body,size_t index) {
            if(expose_prefix) json_prefix=base+"["+body+(index?",":"");
        };
        if(semantic && LocalAnswers::list(p)) {
            auto value=local_answer(p,budget,path);
            if(!value) error("INVARIANT_VIOLATION","Required local value omitted");
            return *value;
        }
        if(p.at("op")=="dictionary") {
            const auto& domains=p.at("domains");std::vector<TableDfa> languages;
            for(const auto& domain:domains) languages.emplace_back(domain);
            std::optional<DictionaryCapacity> capacity;
            if(p.contains("property_counts") && !p.at("property_counts").is_null()) capacity.emplace(p);
            std::string body;std::vector<std::string> excluded;J keys=J::array();
            const auto required=p.value("required_keys",J::array());size_t reserved=0;
            for(const auto& entry:required) {
                const auto& domain=domains.at(entry.at("domain").get<size_t>());
                reserved+=J(entry.at("key").get<std::string>()).dump().size()+2+domain.at("value").at("min_bytes").get<size_t>();
            }
            size_t optional_needed=capacity?capacity->minimum_keys-required.size():0;
            size_t optional_reserve=capacity?capacity->minimum(optional_needed)+optional_needed:0;
            for(const auto& entry:required) {
                const auto& domain=domains.at(entry.at("domain").get<size_t>());
                auto key=entry.at("key").get<std::string>();auto wire=J(key).dump();
                reserved-=wire.size()+2+domain.at("value").at("min_bytes").get<size_t>();
                size_t overhead=2+body.size()+(keys.empty()?0:1)+wire.size()+1;
                if(overhead>budget || reserved>budget-overhead || optional_reserve>budget-overhead-reserved) error("INTERNAL_ERROR","Required dictionary budget invariant");
                committed[path+"/"+pointer(key)+"/@schema"]=J{{"schema_json",domain.at("value_schema_json")}};
                object_position(body,wire+":");
                auto value=run(domain.at("value"),budget-overhead-reserved-optional_reserve,path+"/"+pointer(key),nesting);
                if(!keys.empty()) body+=',';
                body+=wire+":"+value;excluded.push_back(wire);keys.push_back(key);
                committed[path+"/"+pointer(key)]=J{{"serialized_json",value}};
            }
            while(true) {
                object_position(body);
                if(capacity && keys.size()>=capacity->maximum_keys) break;
                if(p.contains("completion_max_properties") && keys.size()>=p.at("completion_max_properties").get<size_t>()) break;
                size_t needed=capacity && keys.size()<capacity->minimum_keys?capacity->minimum_keys-keys.size():0;
                size_t after=needed?needed-1:0;
                size_t suffix=capacity?capacity->minimum(after)+after:0;
                size_t overhead=2+body.size()+(keys.empty()?0:1)+1;
                J options=J::array();std::vector<size_t> indices;
                for(size_t i=0;i<domains.size();++i) {
                    auto minimum=p.contains("completion_key_capacities")
                        ?prepared_fresh_minimum(p.at("completion_key_capacities").at(i),languages[i],excluded)
                        :fresh_language_minimum(languages[i],excluded);
                    if(minimum && p.contains("completion_max_key_bytes") && *minimum>p.at("completion_max_key_bytes").get<size_t>()) continue;
                    size_t value_cost=domains[i].at("value").at("min_bytes").get<size_t>();
                    if(minimum && overhead<=budget && value_cost<=budget-overhead && suffix<=budget-overhead-value_cost && *minimum<=budget-overhead-value_cost-suffix) {
                        J option={{"pattern",domains[i].at("pattern")}};
                        if(domains[i].contains("key_schema_json")) option["schema_json"]=domains[i].at("key_schema_json");
                        options.push_back(option);indices.push_back(i);
                    }
                }
                if(options.empty()) {
                    if(needed) error("INVARIANT_VIOLATION","Property minimum cannot be completed");
                    break;
                }
                if(!needed && choose(path,"CHOICE",J::array({"finish object","add field"}),J{{"role","additional_field_presence"},{"blocked_keys",keys}})==0) break;
                auto i=indices.at(choose(path,"CHOICE",options,J{{"role","additional_key_domain"},{"blocked_keys",keys}}));
                const auto& domain=domains[i];size_t allowance=budget-overhead-domain.at("value").at("min_bytes").get<size_t>()-suffix;
                if(p.contains("completion_max_key_bytes")) allowance=std::min(allowance,p.at("completion_max_key_bytes").get<size_t>());
                object_position(body,"",true);
                auto response=answer(J{{"path",path},{"kind","VALUE"},{"role","additional_field_key"},{"blocked_keys",keys},
                    {"response_codec","json_value_text"},{"canonical_shape","string"},
                    {"schema_constraints",domain.contains("key_schema_json") ? J::parse(domain.at("key_schema_json").get<std::string>()) : J{{"type","string"},{"pattern",domain.at("pattern")}}},
                    {"byte_dfa",J{{"transitions",domain.at("transitions")},{"accepting",domain.at("accepting")}}},
                    {"domain_max_bytes",budget},{"max_value_bytes",allowance},{"excluded_wires",excluded}});
                if(!response.is_string()) error("MODEL_OUTPUT_INVALID","Expected serialized dictionary key");
                auto wire=response.get<std::string>();
                if(wire.size()>allowance || !languages[i].accepts(wire) || std::find(excluded.begin(),excluded.end(),wire)!=excluded.end())
                    error("MODEL_OUTPUT_INVALID","Invalid or duplicate dictionary key");
                if(capacity) capacity->use(i,wire.size());
                size_t reserved_suffix=capacity?capacity->minimum(after)+after:0;
                if(reserved_suffix>budget-overhead-wire.size()) error("INVARIANT_VIOLATION","Property suffix cannot fit");
                auto key=J::parse(wire).get<std::string>();
                committed[path+"/"+pointer(key)+"/@schema"]=J{{"schema_json",domain.at("value_schema_json")}};
                object_position(body,wire+":");
                auto value=run(domain.at("value"),budget-overhead-wire.size()-reserved_suffix,path+"/"+pointer(key),nesting);
                if(!keys.empty()) body+=',';
                body+=wire+":"+value;excluded.push_back(wire);keys.push_back(key);
                committed[path+"/"+pointer(key)]=J{{"serialized_json",value}};
            }
            return "{"+body+"}";
        }
        if(p.at("op")=="distinct_array") {
            const auto& item=p.at("item");TableDfa dfa(item);
            DistinctCapacity capacity(dfa,p.at("capacity_by_length"),p.at("saturation").get<size_t>(),true);
            size_t minimum=p.at("min_items").get<size_t>(),maximum=minimum;
            if(p.at("cost_by_count")[minimum].get<size_t>()>budget) error("INVARIANT_VIOLATION","Distinct array cannot fit");
            while(maximum<p.at("max_items").get<size_t>() && p.at("cost_by_count")[maximum+1].get<size_t>()<=budget) ++maximum;
            size_t count=minimum;
            if(minimum!=maximum) {
                auto response=answer(J{{"path",path},{"kind","COUNT"},{"min_count",minimum},{"max_count",maximum}});
                if(!response.is_number_integer() || response.get<int64_t>()<0 || response.get<uint64_t>()<minimum || response.get<uint64_t>()>maximum)
                    error("MODEL_OUTPUT_INVALID","Expected feasible distinct item count");
                count=response.get<size_t>();
            }
            committed[path+"/@count"]=count;
            if(semantic && LocalAnswers::fieldwise(p)) {
                auto frontier=local_answers.record_array(p,count,budget);
                auto keys=LocalAnswers::record_keys(p);
                auto emit=[&](const std::string& wire){if(!frontier.accept({wire.begin(),wire.end()})) error("INVARIANT_VIOLATION","Distinct array structure invalid");};
                emit("[");
                for(size_t i=0;i<count;++i) {
                    if(i) emit(",");
                    record_value(frontier,keys,path+"/"+std::to_string(i));
                }
                emit("]");return frontier.finish();
            }
            std::vector<size_t> used(capacity.counts.size(),0);std::vector<std::string> excluded;
            std::string body;
            for(size_t i=0;i<count;++i) {
                array_position(body,i);
                size_t remaining=count-i-1;
                size_t reserved=2+body.size()+(i?1:0)+remaining+capacity.minimum(used,remaining);
                if(reserved>budget) error("INVARIANT_VIOLATION","Distinct suffix cannot fit");
                size_t allowance=std::min(budget-reserved,item.at("max_bytes").get<size_t>());
                auto shape=item.at("shape").get<std::string>();
                bool numeric=shape=="integer" || shape=="number";
                J constraints={{"description","Canonical item constraints: "+item.at("schema_json").get<std::string>()}};
                if(shape!="json") constraints["type"]=shape;
                J request={{"path",path+"/"+std::to_string(i)},{"kind","VALUE"},{"response_codec",numeric?"json_number_text":"json_value_text"},
                    {"canonical_shape",shape},{"schema_constraints",constraints},
                    {"byte_dfa",J{{"transitions",item.at("transitions")},{"accepting",item.at("accepting")}}},
                    {"domain_max_bytes",item.at("max_bytes")},{"max_value_bytes",allowance},{"excluded_wires",excluded}};
                auto response=answer(request);
                if(!response.is_string()) error("MODEL_OUTPUT_INVALID","Expected canonical JSON item wire");
                auto wire=response.get<std::string>();
                if(wire.size()>allowance || !dfa.accepts(wire) || std::find(excluded.begin(),excluded.end(),wire)!=excluded.end())
                    error("MODEL_OUTPUT_INVALID","Noncanonical, duplicate or out-of-domain distinct item");
                try { if(parse_raw_json(wire).compact!=wire) error("MODEL_OUTPUT_INVALID","Noncanonical JSON wire"); }
                catch(const std::exception&) {error("MODEL_OUTPUT_INVALID","Invalid canonical JSON value");}
                if(wire.size()>=used.size()) error("INVARIANT_VIOLATION","Distinct wire exceeds capacity histogram");
                ++used[wire.size()];excluded.push_back(wire);
                if(i) body+=',';body+=wire;
                committed[path+"/"+std::to_string(i)]=J{{"serialized_json",wire}};
            }
            return "["+body+"]";
        }
        if(p.at("op")=="distinct_matching_array") {
            auto load=[&](const char* name) -> std::unique_ptr<DistinctPartition> {
                return p.at(name).is_null()?nullptr:std::make_unique<DistinctPartition>(p.at(name));
            };
            auto matching=load("matching_domain"),other=load("other_domain");
            size_t minimum=p.at("min_items").get<size_t>(),maximum=minimum;
            if(p.at("cost_by_count")[minimum].get<size_t>()>budget)
                error("INVARIANT_VIOLATION","Distinct matching array cannot fit");
            while(maximum<p.at("max_items").get<size_t>() && p.at("cost_by_count")[maximum+1].get<size_t>()<=budget) ++maximum;
            size_t count=minimum;
            if(minimum!=maximum) {
                auto a=answer(J{{"path",path},{"kind","COUNT"},{"min_count",minimum},{"max_count",maximum}});
                if(!a.is_number_integer() || a.get<int64_t>()<0 || a.get<uint64_t>()<minimum || a.get<uint64_t>()>maximum)
                    error("MODEL_OUTPUT_INVALID","Expected feasible distinct matching length");
                count=a.get<size_t>();
            }
            committed[path+"/@count"]=count;
            if(semantic && LocalAnswers::fieldwise(p)) {
                auto frontier=local_answers.record_array(p,count,budget);
                auto keys=LocalAnswers::record_keys(p);
                auto emit=[&](const std::string& wire){if(!frontier.accept({wire.begin(),wire.end()})) error("INVARIANT_VIOLATION","Distinct array structure invalid");};
                emit("[");
                for(size_t i=0;i<count;++i) {
                    if(i) emit(",");
                    record_value(frontier,keys,path+"/"+std::to_string(i));
                }
                emit("]");return frontier.finish();
            }
            auto mp=DistinctPartition::prefixes(matching,count),up=DistinctPartition::prefixes(other,count);
            J choices=J::array();std::vector<size_t> feasible;
            size_t low=p.at("min_contains").get<size_t>(),high=std::min(count,p.at("max_contains").get<size_t>());
            for(size_t k=low;k<=high;++k) if(k<mp.size() && count-k<up.size() &&
                    2+(count?count-1:0)+mp[k]+up[count-k]<=budget) {
                choices.push_back(J{{"matching_items",k}});feasible.push_back(k);
            }
            J context={{"matching_schema",p.at("matching_schema")},{"role","contains_count"},{"total_items",count}};
            size_t matches=feasible.at(choose(path,"CHOICE",choices,context));
            committed[path+"/@matching_count"]=matches;std::string body;
            for(size_t i=0;i<count;++i) {
                array_position(body,i);
                size_t remaining=count-i;J options=J::array();std::vector<bool> selections;
                if(remaining>matches) {options.push_back(J{{"matches_contains",false}});selections.push_back(false);}
                if(matches) {options.push_back(J{{"matches_contains",true}});selections.push_back(true);}
                auto item_path=path+"/"+std::to_string(i);
                J selection_context={{"role","contains_partition"},{"matching_schema",p.at("matching_schema")}};
                bool selected=selections.at(choose(item_path,"CHOICE",options,selection_context));
                auto& group=selected?matching:other;
                size_t future_matches=matches-(selected?1:0),future_other=remaining-1-future_matches;
                size_t suffix=DistinctPartition::minimum(matching,future_matches)+DistinctPartition::minimum(other,future_other);
                size_t reserved=2+body.size()+(i?1:0)+(remaining-1)+suffix;
                if(!group || reserved>budget) error("INVARIANT_VIOLATION","Distinct partition suffix cannot fit");
                const auto& item=group->item;
                size_t allowance=std::min(budget-reserved,item.at("max_bytes").get<size_t>());
                auto shape=item.at("shape").get<std::string>();bool numeric=shape=="integer" || shape=="number";
                J predicate=p.at("matching_schema");
                selected_contains[item_path]=selected?predicate:J{{"not",predicate}};
                J constraints={{"description","Canonical item constraints: "+item.at("schema_json").get<std::string>()}};
                if(shape!="json") constraints["type"]=shape;
                auto response=answer(J{{"path",item_path},{"kind","VALUE"},{"response_codec",numeric?"json_number_text":"json_value_text"},
                    {"canonical_shape",shape},{"schema_constraints",constraints},{"byte_dfa",J{{"transitions",item.at("transitions")},{"accepting",item.at("accepting")}}},
                    {"domain_max_bytes",item.at("max_bytes")},{"max_value_bytes",allowance},{"excluded_wires",group->excluded}});
                selected_contains.erase(item_path);
                if(!response.is_string()) error("MODEL_OUTPUT_INVALID","Expected canonical distinct item wire");
                auto wire=response.get<std::string>();
                if(wire.size()>allowance || !group->dfa.accepts(wire) ||
                        std::find(group->excluded.begin(),group->excluded.end(),wire)!=group->excluded.end())
                    error("MODEL_OUTPUT_INVALID","Noncanonical, duplicate or out-of-partition distinct item");
                try {if(parse_raw_json(wire).compact!=wire) error("MODEL_OUTPUT_INVALID","Noncanonical JSON wire");}
                catch(const std::exception&) {error("MODEL_OUTPUT_INVALID","Invalid canonical JSON value");}
                if(wire.size()>=group->used.size()) error("INVARIANT_VIOLATION","Distinct item exceeds capacity histogram");
                ++group->used[wire.size()];group->excluded.push_back(wire);
                if(i) body+=',';body+=wire;matches=future_matches;
                committed[item_path]=J{{"serialized_json",wire}};
            }
            return "["+body+"]";
        }
        if(p.at("op")=="unique_array") {
            auto values=p.at("values").get<std::vector<J>>();
            auto matches=p.at("matching").get<std::vector<bool>>();
            size_t minimum=p.at("min_items").get<size_t>(),maximum=minimum;
            for(size_t n=minimum;n<=p.at("max_items").get<size_t>();++n) {
                if(p.at("cost_by_count")[n].get<size_t>()>budget) break;
                maximum=n;
            }
            if(p.at("cost_by_count")[minimum].get<size_t>()>budget) error("INVARIANT_VIOLATION","Unique array cannot fit");
            size_t count=minimum;
            if(minimum!=maximum) {
                auto a=answer(J{{"path",path},{"kind","COUNT"},{"min_count",minimum},{"max_count",maximum}});
                if(!a.is_number_integer() || a.get<int64_t>()<0 || a.get<uint64_t>()<minimum || a.get<uint64_t>()>maximum)
                    error("MODEL_OUTPUT_INVALID","Expected feasible unique item count");
                count=a.get<size_t>();
            }
            committed[path+"/@count"]=count;
            UniquePrefixes initial(values,matches);J counts=J::array();std::vector<size_t> feasible;
            size_t m=initial.matching.size()-1,u=initial.other.size()-1;
            size_t first=std::max(p.at("min_contains").get<size_t>(),count>u?count-u:0);
            size_t last=std::min({p.at("max_contains").get<size_t>(),count,m});
            for(size_t k=first;k<=last;++k) if(2+(count?count-1:0)+initial.matching[k]+initial.other[count-k]<=budget) {
                counts.push_back(J{{"matching_items",k}});feasible.push_back(k);
            }
            J matching_values=J::array();for(size_t j=0;j<values.size();++j) if(matches[j]) matching_values.push_back(values[j]);
            size_t matches_left=feasible.at(choose(path,"CHOICE",counts,J{{"role","contains_count"},{"matching_values",matching_values},{"total_items",count}}));
            committed[path+"/@matching_count"]=matches_left;std::string body;
            for(size_t i=0;i<count;++i) {
                array_position(body,i);
                size_t remaining=count-i-1;UniquePrefixes prefixes(values,matches);
                J options=J::array();std::vector<size_t> indices;
                for(size_t j=0;j<values.size();++j) {
                    size_t selected=matches[j]?1:0;
                    if(matches_left<selected) continue;
                    size_t need_m=matches_left-selected;
                    if(need_m>remaining) continue;
                    size_t need_u=remaining-need_m;
                    if(need_m>prefixes.matching.size()-1-selected || need_u>prefixes.other.size()-1-(1-selected)) continue;
                    auto cheapest=[&](bool group,size_t needed) {
                        const auto& prefix=group?prefixes.matching:prefixes.other;
                        return matches[j]==group && prefixes.rank[j]<needed?prefix[needed+1]-cost(values[j]):prefix[needed];
                    };
                    size_t needed=body.size()+2+(i?1:0)+cost(values[j])+remaining+cheapest(true,need_m)+cheapest(false,need_u);
                    if(needed<=budget) {options.push_back(values[j]);indices.push_back(j);}
                }
                auto index=indices.at(choose(path+"/"+std::to_string(i),"CHOICE",options));
                auto wire=values[index].dump();if(i) body+=',';body+=wire;
                committed[path+"/"+std::to_string(i)]=J{{"serialized_json",wire}};
                if(matches[index]) --matches_left;
                values.erase(values.begin()+index);matches.erase(matches.begin()+index);
            }
            return "["+body+"]";
        }
        if(p.at("op")=="matching_array" || p.at("op")=="partitioned_array") {
            const bool partitioned=p.at("op")=="partitioned_array";
            MatchingCosts costs(p);
            size_t minimum=p.at("min_items").get<size_t>();
            if(costs.minimum(p,minimum)>budget) error("INVARIANT_VIOLATION","Matching array cannot fit");
            size_t maximum=(budget-1)/(std::min(costs.matching,costs.other)+1);
            if(!p.at("max_items").is_null()) maximum=std::min(maximum,p.at("max_items").get<size_t>());
            // Minimum byte cost is monotone in length. Retain every feasible
            // length while excluding lengths that would strand a required match.
            size_t left=minimum,right=std::max(minimum,maximum);
            while(left<right) {size_t mid=left+(right-left+1)/2;if(costs.minimum(p,mid)<=budget) left=mid;else right=mid-1;}
            maximum=left;size_t count=minimum;
            if(minimum!=maximum) {
                auto a=answer(J{{"path",path},{"kind","COUNT"},{"min_count",minimum},{"max_count",maximum}});
                if(!a.is_number_integer() || a.get<int64_t>()<0 || a.get<uint64_t>()<minimum || a.get<uint64_t>()>maximum)
                    error("MODEL_OUTPUT_INVALID","Expected feasible matching-array length");
                count=a.get<size_t>();
            }
            committed[path+"/@count"]=count;
            const J empty=J::array();
            const auto& values=partitioned?empty:p.at("values");
            const auto& matches=partitioned?empty:p.at("matching");
            auto [lo,hi]=costs.interval(p,count);J options=J::array(),matching_values=J::array();std::vector<size_t> counts;
            if(partitioned) matching_values=p.at("matching_values");
            else for(size_t i=0;i<values.size();++i) if(matches[i].get<bool>()) matching_values.push_back(values[i]);
            for(size_t k=lo;k<=hi;++k) if(2+(count?count-1:0)+costs.suffix(count,k)<=budget) {
                counts.push_back(k);options.push_back(J{{"matching_items",k}});
            }
            J match_context={{"matching_values",matching_values}};
            if(partitioned && !p.at("matching_schema").is_null())
                match_context=J{{"matching_schema",p.at("matching_schema")}};
            if(partitioned && !p.at("matching_field").is_null()) match_context["matching_field"]=p.at("matching_field");
            J count_context=match_context;count_context["role"]="contains_count";count_context["total_items"]=count;
            size_t remaining_matches=counts.at(choose(path,"CHOICE",options,count_context));
            committed[path+"/@matching_count"]=remaining_matches;std::string body;
            for(size_t i=0;i<count;++i) {
                array_position(body,i);
                J choices=J::array();std::vector<size_t> indices;size_t remaining=count-i-1;
                if(partitioned) {
                    for(size_t selected=0;selected<2;++selected) {
                        const auto& child=p.at(selected?"matching_item":"other_item");
                        if(child.is_null() || selected>remaining_matches) continue;
                        size_t suffix=costs.suffix(remaining,remaining_matches-selected);
                        if(suffix==MatchingCosts::absent) continue;
                        size_t reserve=body.size()+2+(i?1:0)+remaining+suffix;
                        if(reserve+child.at("min_bytes").get<size_t>()<=budget) {
                            choices.push_back(J{{"matches_contains",selected==1}});indices.push_back(selected);
                        }
                    }
                    const auto item_path=path+"/"+std::to_string(i);
                    J partition_context=match_context;partition_context["role"]="contains_partition";
                    size_t selected=indices.at(choose(item_path,"CHOICE",choices,partition_context));
                    size_t reserve=body.size()+2+(i?1:0)+remaining+
                        costs.suffix(remaining,remaining_matches-selected);
                    auto scope=item_path;
                    if(!p.at("matching_field").is_null())
                        scope+="/"+pointer(p.at("matching_field").get<std::string>());
                    J predicate=p.at("matching_schema").is_null()
                        ?J{{"enum",p.at("matching_values")}}:p.at("matching_schema");
                    selected_contains[scope]=selected?predicate:J{{"not",predicate}};
                    auto wire=run(p.at(selected?"matching_item":"other_item"),budget-reserve,item_path,nesting);
                    selected_contains.erase(scope);
                    if(i) body+=',';
                    body+=wire;remaining_matches-=selected;
                    committed[item_path]=J{{"serialized_json",wire}};
                    continue;
                }
                for(size_t j=0;j<values.size();++j) {
                    size_t selected=matches[j].get<bool>()?1:0;
                    if(selected>remaining_matches) continue;
                    size_t suffix=costs.suffix(remaining,remaining_matches-selected);
                    if(suffix==MatchingCosts::absent) continue;
                    if(body.size()+2+(i?1:0)+cost(values[j])+remaining+suffix<=budget) {choices.push_back(values[j]);indices.push_back(j);}
                }
                size_t j=indices.at(choose(path+"/"+std::to_string(i),"CHOICE",choices));
                auto wire=values[j].dump();if(i) body+=',';body+=wire;
                committed[path+"/"+std::to_string(i)]=J{{"serialized_json",wire}};
                if(matches[j].get<bool>()) --remaining_matches;
            }
            return "["+body+"]";
        }
        if(p.at("op")=="tuple") {
            size_t minimum=p.at("min_items").get<size_t>(),maximum=p.at("max_items").get<size_t>();
            if(tuple_cost(p,minimum)>budget) error("INVARIANT_VIOLATION","Tuple cannot fit");
            size_t low=minimum,high=maximum;
            while(low<high) {
                size_t middle=low+(high-low+1)/2;
                if(tuple_cost(p,middle)<=budget) low=middle; else high=middle-1;
            }
            maximum=low;size_t count=minimum;
            if(minimum!=maximum) {
                J a=answer(J{{"path",path},{"kind","COUNT"},{"min_count",minimum},{"max_count",maximum}});
                if(!a.is_number_integer() || a.get<int64_t>()<0 || a.get<uint64_t>()<minimum || a.get<uint64_t>()>maximum)
                    error("MODEL_OUTPUT_INVALID","Expected feasible tuple length");
                count=a.get<size_t>();
            }
            committed[path+"/@count"]=count;
            auto item=[&](size_t i)->const J& {return i<p.at("prefix").size()?p.at("prefix")[i]:p.at("tail");};
            size_t suffix=tuple_cost(p,count)-2-(count?count-1:0);
            std::string body;
            for(size_t i=0;i<count;++i) {
                array_position(body,i);
                const auto& child=item(i);suffix-=child.at("min_bytes").get<size_t>();
                size_t reserve=body.size()+2+(i?1:0)+(count-i-1)+suffix;
                auto value=run(child,budget-reserve,path+"/"+std::to_string(i),nesting);
                if(i) body+=',';
                body+=value;
                committed[path+"/"+std::to_string(i)]=J{{"serialized_json",value}};
            }
            return "["+body+"]";
        }
        if(p.at("op")=="array") {
            if(budget<2) error("INVARIANT_VIOLATION","Array cannot fit");
            size_t minimum=p.at("min_items").get<size_t>();
            size_t item_cost=p.at("item").is_null()?0:p.at("item").at("min_bytes").get<size_t>();
            size_t maximum=p.at("item").is_null()?0:(budget-1)/(item_cost+1);
            if(!p.at("max_items").is_null()) maximum=std::min(maximum,p.at("max_items").get<size_t>());
            if(minimum>maximum) error("INVARIANT_VIOLATION","No feasible array count");
            size_t count=minimum;
            if(minimum!=maximum) {
                J a=answer(J{{"path",path},{"kind","COUNT"},{"min_count",minimum},{"max_count",maximum}});
                if(!a.is_number_integer() || a.get<int64_t>()<0 || a.get<uint64_t>()<minimum || a.get<uint64_t>()>maximum)
                    error("MODEL_OUTPUT_INVALID","Expected feasible item count");
                count=a.get<size_t>();
            }
            committed[path+"/@count"]=count;
            std::string body;
            for(size_t i=0;i<count;++i) {
                array_position(body,i);
                size_t reserve=body.size()+2+(i?1:0)+(count-i-1)*(item_cost+1);
                auto value=run(p.at("item"),budget-reserve,path+"/"+std::to_string(i),nesting);
                if(i) body+=',';
                body+=value;
                committed[path+"/"+std::to_string(i)]=J{{"serialized_json",value}};
            }
            return "["+body+"]";
        }
        if(p.at("op")=="number") {
            bool integer=p.at("integer").get<bool>();
            J a=answer(J{{"path",path},{"kind","VALUE"},{"response_codec","json_number_text"},
                {"schema_constraints",J{{"type",integer?"integer":"number"}}},{"max_value_bytes",budget}});
            if(!a.is_string()) error("MODEL_OUTPUT_INVALID","Expected serialized number");
            std::string value;
            try { value=number_text(a.get<std::string>(),integer); }
            catch(const std::exception&) { error("MODEL_OUTPUT_INVALID","Invalid numeric value"); }
            if(value.size()>budget) error("MODEL_OUTPUT_INVALID","Number exceeds reserved budget");
            return value;
        }
        if(p.at("op")=="number_dfa") {
            TableDfa dfa(p);bool integer=p.at("integer").get<bool>();
            J request={{"path",path},{"kind","VALUE"},{"response_codec","json_number_text"},
                {"schema_constraints",J{{"type",integer?"integer":"number"},{"description","Numeric constraints: "+p.at("constraints_json").get<std::string>()}}},
                {"byte_dfa",J{{"transitions",p.at("transitions")},{"accepting",p.at("accepting")}}},{"max_value_bytes",budget}};
            if(p.contains("max_bytes") && !p.at("max_bytes").is_null()) {
                auto maximum=p.at("max_bytes").get<size_t>();
                request["domain_max_bytes"]=maximum;
                request["max_value_bytes"]=std::min(budget,maximum);
            }
            J a=answer(request);
            if(!a.is_string()) error("MODEL_OUTPUT_INVALID","Expected serialized number");
            std::string value;
            try {value=number_text(a.get<std::string>(),integer);}
            catch(const std::exception&) {error("MODEL_OUTPUT_INVALID","Invalid numeric value");}
            if(value.size()>budget || !dfa.accepts(value)) error("MODEL_OUTPUT_INVALID","Number violates compiled numeric language");
            return value;
        }
        if(p.at("op")=="string_dfa") {
            TableDfa dfa(p);
            if(static_cast<size_t>(dfa.distance[0])>budget) error("INVARIANT_VIOLATION","Regex string cannot fit");
            J schema={{"type","string"},{"pattern",p.at("pattern")},{"minLength",p.at("min_chars")}};
            if(!p.at("max_chars").is_null()) schema["maxLength"]=p.at("max_chars");
            J request={{"path",path},{"kind","VALUE"},{"schema_constraints",schema},
                {"byte_dfa",J{{"transitions",p.at("transitions")},{"accepting",p.at("accepting")}}},{"max_value_bytes",budget}};
            if(p.contains("max_bytes") && !p.at("max_bytes").is_null()) {
                auto maximum=p.at("max_bytes").get<size_t>();
                request["domain_max_bytes"]=maximum;
                request["max_value_bytes"]=std::min(budget,maximum);
            }
            auto wire=string_answer(request);
            if(wire.size()>budget || !dfa.accepts(wire)) error("MODEL_OUTPUT_INVALID","String violates compiled regular language");
            return wire;
        }
        if(p.at("op")=="string") {
            if(budget<2 || p.at("min_bytes").get<size_t>()>budget) error("INVARIANT_VIOLATION","String cannot fit");
            J schema={{"type","string"},{"minLength",p.at("min_chars")}};
            if(!p.at("max_chars").is_null()) schema["maxLength"]=p.at("max_chars");
            auto serialized=string_answer(J{{"path",path},{"kind","VALUE"},{"schema_constraints",schema},{"max_value_bytes",budget}});
            StringPrefix prefix(p.at("min_chars").get<size_t>(),
                p.at("max_chars").is_null()?SIZE_MAX:p.at("max_chars").get<size_t>(),budget);
            if(!prefix.consume(serialized) || !prefix.complete())
                error("MODEL_OUTPUT_INVALID","String violates length or byte budget");
            return serialized;
        }
        if(p.at("op")=="literal_choices") {
            J available=J::array();std::vector<std::string> wires;
            for(const auto& candidate:p.at("wires")) {
                auto wire=candidate.get<std::string>();
                if(wire.size()<=budget) {wires.push_back(wire);available.push_back(J{{"serialized_json",wire}});}
            }
            return wires.at(choose(path,"CHOICE",available,J{{"role","literal_choice"}}));
        }
        if(p.at("op")=="finite") {
            J available=J::array();
            for(const auto& v:p.at("values")) if(cost(v)<=budget) available.push_back(v);
            auto i=choose(path,"CHOICE",available); return available.at(i).dump();
        }
        if(p.at("op")=="union") {
            J options=J::array(); std::vector<size_t> indices;
            const auto& branches=p.at("branches");
            for(size_t i=0;i<branches.size();++i) if(branches[i].at("plan").at("min_bytes").get<size_t>()<=budget) {
                options.push_back(branches[i].at("option")); indices.push_back(i);
            }
            auto index=choose(path,"CHOICE",options);
            return run(branches[indices[index]].at("plan"),budget,path,nesting,object_fragment,leading_comma);
        }
        if(p.at("op")=="dispatch") {
            J options=J::array(); std::vector<size_t> indices;
            const auto& branches=p.at("branches");
            for(size_t i=0;i<branches.size();++i) if(branches[i].at("plan").at("min_bytes").get<size_t>()<=budget) {
                options.push_back(branches[i].at("option")); indices.push_back(i);
            }
            auto index=choose(path+"/"+pointer(p.at("controller").get<std::string>()),"CHOICE",options,J{{"role","conditional_choice"}});
            const auto& branch=branches[indices[index]];
            committed[path+"/"+pointer(p.at("controller").get<std::string>())]=branch.at("present").get<bool>()
                ? J{{"serialized_json",branch.at("value_wire")}} : J{{"present",false}};
            return run(branches[indices[index]].at("plan"),budget,path,nesting,object_fragment,leading_comma);
        }
        if(p.at("op")=="object_merge") {
            const auto& parts=p.at("parts");std::string body;
            std::vector<size_t> suffix(parts.size()+1,0);
            for(size_t j=parts.size();j-->0;) {
                auto minimum=parts[j].at("plan").at("min_bytes").get<size_t>();
                suffix[j]=suffix[j+1];
                if(minimum>2) suffix[j]+=minimum-2+(suffix[j+1]?1:0);
            }
            for(size_t i=0;i<parts.size();++i) {
                size_t future=suffix[i+1];
                size_t reserve=body.size()+(body.empty()?0:1)+future+(future?1:0);
                // An empty component needs its temporary braces only. Those
                // braces are removed when concatenating the object fragments.
                size_t allowance=reserve<=budget?std::max(size_t{2},budget-reserve):2;
                object_position(body);
                auto fragment=run(parts[i].at("plan"),allowance,path,nesting,true,initial_comma || !body.empty());
                if(fragment.size()<2 || fragment.front()!='{' || fragment.back()!='}')
                    error("INVARIANT_VIOLATION","Partition emitted a non-object");
                if(fragment.size()>2) {
                    if(!body.empty()) body+=',';
                    body.append(fragment,1,fragment.size()-2);
                }
                if(2+body.size()>budget) error("INVARIANT_VIOLATION","Object partition exceeded budget");
            }
            return "{"+body+"}";
        }
        if(p.at("op")=="counted_object") {
            std::string body;size_t emitted=0;
            const auto& slots=p.at("slots");const auto& costs=p.at("completion_costs");
            for(size_t i=0;i<slots.size();++i) {
                object_position(body);
                const auto& slot=slots[i];auto name=slot.at("name").get<std::string>();
                size_t overhead=2+body.size()+cost(name)+1+(emitted?1:0);
                auto omit_cost=costs[i+1][emitted].get<int64_t>();
                auto tail=costs[i+1][emitted+1].get<int64_t>();
                auto minimum_value=slot.at("plan").at("min_bytes").get<size_t>();
                bool fits=tail>=0 && overhead<=budget && static_cast<size_t>(tail)<=budget-overhead
                    && minimum_value<=budget-overhead-static_cast<size_t>(tail);
                bool include=slot.at("required").get<bool>();std::optional<std::string> atomic;
                bool omit_fits=omit_cost>=0 && 2+body.size()+static_cast<size_t>(omit_cost)<=budget;
                if(!include && semantic && omit_fits && (LocalAnswers::scalar(slot.at("plan")) || LocalAnswers::list(slot.at("plan")))) {
                    atomic=local_answer(slot.at("plan"),fits?budget-overhead-static_cast<size_t>(tail):0,
                                        path+"/"+pointer(name),true,fits);
                    include=atomic.has_value();
                } else if(!include) {
                    J options=J::array();std::vector<bool> choices;
                    if(omit_cost>=0 && 2+body.size()+static_cast<size_t>(omit_cost)<=budget) {
                        options.push_back("omit");choices.push_back(false);
                    }
                    if(fits) { options.push_back("include");choices.push_back(true); }
                    if(options.empty()) error("INVARIANT_VIOLATION","No feasible property choice");
                    include=choices.at(choose(path+"/"+pointer(name),"PRESENCE",options));
                }
                if(include) {
                    if(!fits) error("INVARIANT_VIOLATION","Required counted field cannot fit");
                    object_position(body,J(name).dump()+":");
                    auto value=atomic?*atomic:run(slot.at("plan"),budget-overhead-static_cast<size_t>(tail),
                                   path+"/"+pointer(name),nesting);
                    if(emitted++) body+=',';
                    body+=J(name).dump()+":"+value;
                    committed[path+"/"+pointer(name)]=J{{"serialized_json",value}};
                }
            }
            return "{"+body+"}";
        }
        std::string body; size_t emitted=0; const auto& slots=p.at("slots");
        std::vector<bool> required,omitted(slots.size(),false);
        for(const auto& slot:slots) required.push_back(slot.at("required").get<bool>());
        for(size_t i=0;i<slots.size();++i) {
            object_position(body);
            const auto& s=slots[i]; auto name=s.at("name").get<std::string>();
            // Exact required suffix cost, including commas relative to current output.
            auto candidate=required;bool compatible=true;
            if(s.contains("requires")) for(const auto& key:s.at("requires")) {
                size_t j=key.get<size_t>();if(omitted[j]) compatible=false;candidate[j]=true;
            }
            auto reserve=[&](bool include) {
                size_t total=body.size()+2, count=emitted;
                if(include) { total+=cost(name)+1+(count?1:0); ++count; }
                for(size_t j=i+1;j<slots.size();++j) if(candidate[j]) {
                    total+=cost(slots[j].at("name"))+1+slots[j].at("plan").at("min_bytes").get<size_t>()+(count?1:0); ++count;
                }
                return total;
            };
            auto overhead=reserve(true);
            bool fits=compatible && overhead<=budget && s.at("plan").at("min_bytes").get<size_t>()<=budget-overhead;
            bool include=required[i];std::optional<std::string> atomic;
            if(!include && semantic && (LocalAnswers::scalar(s.at("plan")) || LocalAnswers::list(s.at("plan")))) {
                atomic=local_answer(s.at("plan"),fits?budget-overhead:0,path+"/"+pointer(name),true,fits);
                include=atomic.has_value();
            } else if(!include) {
                J options=J::array({"omit"}); if(fits) options.push_back("include");
                include=choose(path+"/"+pointer(name),"PRESENCE",options)==1;
            }
            if(include) {
                if(!fits) error("INVARIANT_VIOLATION","Required field cannot fit");
                required=candidate;
                object_position(body,J(name).dump()+":");
                auto value=atomic?*atomic:run(s.at("plan"),budget-overhead,path+"/"+pointer(name),nesting);
                if(emitted++) body+=',';
                body+=J(name).dump()+":"+value;
                committed[path+"/"+pointer(name)]=J{{"serialized_json",value}};
            } else omitted[i]=true;
        }
        if(p.at("open").get<bool>()) {
            // This codec is fixed, independent of schemas and output budgets.
            const J& key_language=[&]() -> const J& {
                if(p.contains("completion_key_dfa")) return p.at("completion_key_dfa");
                static const J legacy_language=string_length_dfa(0,SIZE_MAX,2);
                return legacy_language;
            }();
            const TableDfa key_dfa(key_language);
            std::vector<std::string> excluded;
            J blocked=p.at("declared_keys");
            for(const auto& key:blocked) excluded.push_back(key.dump());
            while(true) {
                object_position(body);
                if(p.contains("completion_max_properties") && emitted>=p.at("completion_max_properties").get<size_t>()) break;
                size_t overhead=2+body.size()+(emitted?1:0)+1; // braces, comma, colon
                auto fresh=p.contains("completion_key_capacities")
                    ?prepared_fresh_minimum(p.at("completion_key_capacities").at(0),key_dfa,excluded)
                    :std::optional<size_t>(fresh_string_minimum(excluded));
                if(!fresh) break;
                size_t minimum_key=*fresh;
                if(p.contains("completion_max_key_bytes") && minimum_key>p.at("completion_max_key_bytes").get<size_t>()) break;
                size_t minimum_value=p.at("additional_value").at("min_bytes").get<size_t>();
                if(overhead>budget || minimum_value>budget-overhead || minimum_key>budget-overhead-minimum_value) break;
                J details={{"role","additional_field_presence"},{"blocked_keys",blocked}};
                if(choose(path,"CHOICE",J::array({"finish object","add field"}),details)==0) break;
                size_t allowance=budget-overhead-minimum_value; // reserve the typed value minimum
                if(p.contains("completion_max_key_bytes")) allowance=std::min(allowance,p.at("completion_max_key_bytes").get<size_t>());
                object_position(body,"",true);
                J response=answer(J{{"path",path},{"kind","VALUE"},{"role","additional_field_key"},
                    {"blocked_keys",blocked},{"response_codec","json_value_text"},{"canonical_shape","string"},
                    {"schema_constraints",J{{"type","string"}}},{"byte_dfa",key_language},
                    {"max_value_bytes",allowance},{"excluded_wires",excluded}});
                if(!response.is_string()) error("MODEL_OUTPUT_INVALID","Expected canonical JSON key wire");
                auto key_wire=response.get<std::string>();
                if(key_wire.size()>allowance || !key_dfa.accepts(key_wire)
                    || std::find(excluded.begin(),excluded.end(),key_wire)!=excluded.end())
                    error("MODEL_OUTPUT_INVALID","Duplicate, declared or invalid additional key");
                auto key=J::parse(key_wire).get<std::string>();
                object_position(body,key_wire+":");
                auto value=run(p.at("additional_value"),budget-overhead-key_wire.size(),path+"/"+pointer(key),nesting);
                if(emitted++) body+=',';
                body+=key_wire+":"+value;
                excluded.push_back(key_wire);blocked.push_back(key);
                committed[path+"/"+pointer(key)]=J{{"serialized_json",value}};
            }
        }
        std::string result="{"+body+"}";
        if(result.size()>budget) error("INVARIANT_VIOLATION","Output exceeded budget");
        return result;
    }
};
J load(const char* path,bool artifact=false) {
    std::ifstream f(path);if(!f) error("INPUT_ERROR","Cannot open input");
    if(!artifact) return J::parse(f);
    std::string text((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
    return J::parse(without_root_member(text,"source_schema"));
}
int main(int argc,char** argv) {
    try {
        if(argc!=3) error("INVALID_REQUEST","Usage: schema-runtime ARTIFACT ANSWERS_FILE_OR_--interactive");
        const std::string mode=argv[2];
        const bool semantic=mode=="--interactive-semantic" || mode=="--interactive-semantic-ready";
        const bool stream=mode=="--interactive-stream" || mode=="--interactive-stream-ready";
        const bool expose_prefix=mode=="--interactive-prefix" || mode=="--interactive-prefix-ready";
        const bool report_ready=mode=="--interactive-ready" || mode=="--interactive-prefix-ready" || mode=="--interactive-stream-ready" || mode=="--interactive-semantic-ready";
        const bool interactive=semantic || report_ready || expose_prefix || stream || mode=="--interactive";
        J a=load(argv[1],true);
        if((a.at("version")!="value-plan-v31" && a.at("version")!="value-plan-v32" && a.at("version")!="value-plan-v33" && a.at("version")!="value-plan-v34") || a.at("cost_model")!="compact-utf8-json-bytes-v1") error("INVALID_ARTIFACT","Version mismatch");
        auto b=a.at("max_output_bytes");
        // A derived construction bound is not a requested allocation. Do not
        // reject a compact plan because its largest possible output is large.
        if(!b.is_number_integer() || (!b.is_number_unsigned() && b.get<int64_t>()<0))
            error("INVALID_ARTIFACT","Invalid budget");
        if(b.get<uint64_t>()>std::numeric_limits<size_t>::max())
            error("RESOURCE_CAPACITY_UNAVAILABLE","Construction bound cannot be represented by this host");
        size_t budget=b.get<size_t>();
        if(a.at("max_unconstrained_nesting")!=Executor::max_unconstrained_nesting) error("INVALID_ARTIFACT","Unsupported nesting limit");
        const auto& procedures=a.at("procedures");
        if(!procedures.is_array()) error("INVALID_ARTIFACT","Procedures must be an array");
        std::vector<size_t> procedure_costs;
        for(const auto& body:procedures) procedure_costs.push_back(check_plan(body,procedure_costs));
        if(check_plan(a.at("plan"),procedure_costs)>budget) error("INVALID_ARTIFACT","Infeasible plan");
        J answers=interactive?J::array():load(argv[2]); if(!answers.is_array()) error("MODEL_OUTPUT_INVALID","Answers must be an array");
        const auto& number=a.at("unconstrained_number");
        if((number.at("op")!="number" && number.at("op")!="number_dfa") || number.at("integer")!=false || check_plan(number)!=1)
            error("INVALID_ARTIFACT","Invalid unrestricted numeric constructor");
        Executor ex{answers};ex.procedures=procedures;ex.unconstrained_number=number;ex.interactive=interactive;ex.expose_prefix=expose_prefix;ex.semantic=semantic;
        if(a.contains("completion_token_policy")) {
            const auto tokens=a.at("completion_token_policy").at("max_hole_tokens");
            if(!tokens.is_number_unsigned() && (!tokens.is_number_integer() || tokens.get<int64_t>()<=0))
                error("INVALID_ARTIFACT","Invalid hole token limit");
            ex.max_hole_tokens=tokens.get<size_t>();
            if(!ex.max_hole_tokens || !semantic) error("INVALID_REQUEST","Token policy requires semantic execution");
            ex.hole_token_limits=a.at("completion_token_policy").value("hole_token_limits",J::object());
            if(!ex.hole_token_limits.is_object()) error("INVALID_ARTIFACT","Invalid per-hole token limits");
            for(const auto& item:ex.hole_token_limits.items()) {
                const auto& value=item.value();
                if((!item.key().empty() && item.key()[0]!='/') || !value.is_number_integer() ||
                   value.get<int64_t>()<=0 || value.get<uint64_t>()>ex.max_hole_tokens)
                    error("INVALID_ARTIFACT","Invalid per-hole token limit");
            }
        }
        if(semantic) {
            ex.local_answers.set_procedures(ex.procedures);
            ex.local_answers.prepare(a.at("plan"),budget);
            ex.local_answers.prepare(ex.procedures,budget);
            ex.local_answers.prepare_missing();
        }
        std::unique_ptr<StreamFrontier> stream_frontier;
        if(stream) stream_frontier=std::make_unique<StreamFrontier>(a);
        if(report_ready) {
            std::cout<<"{\"status\":\"ready\"}"<<std::endl;
            std::string command;
            if(!std::getline(std::cin,command) || J::parse(command)!=J{{"op","start"}})
                error("INVALID_REQUEST","Expected generation start handshake");
        }
        if(stream) {
            auto& frontier=*stream_frontier;
            std::cout<<frontier.event().dump()<<'\n'<<std::flush;
            std::string line;
            std::vector<std::vector<unsigned char>> vocabulary;
            std::unique_ptr<StreamVocabulary> vocabulary_trie;
            auto token_bytes=[](const J& values) {
                if(!values.is_array()) error("INVALID_REQUEST","Token bytes must be an array");
                std::vector<unsigned char> bytes;
                for(const auto& value:values) {
                    if(!value.is_number_integer() || value.get<int64_t>()<0 || value.get<int64_t>()>255)
                        error("INVALID_REQUEST","Token byte outside 0..255");
                    bytes.push_back(static_cast<unsigned char>(value.get<int>()));
                }
                return bytes;
            };
            while(std::getline(std::cin,line)) {
                J command=J::parse(line);auto operation=command.at("op").get<std::string>();
                if(operation=="register_vocabulary") {
                    vocabulary.clear();
                    for(const auto& token:command.at("vocabulary")) vocabulary.push_back(token_bytes(token));
                    std::vector<size_t> eos=command.value("eos_ids",std::vector<size_t>{});
                    if(command.contains("eos_id")) eos.push_back(command.at("eos_id").get<size_t>());
                    vocabulary_trie=std::make_unique<StreamVocabulary>(vocabulary,eos);
                    std::cout<<J{{"status","stream_vocabulary"},{"size",vocabulary.size()},
                        {"single_byte_coverage",vocabulary_trie->byte_coverage()},
                        {"completion_token_upper_bound",vocabulary_trie->byte_coverage()==256 && frontier.remaining_byte_allowance()<SIZE_MAX?J(frontier.remaining_byte_allowance()+1):J(nullptr)}}.dump()<<'\n'<<std::flush;
                } else if(operation=="mask") {
                    J mask=J::array();
                    if(command.contains("vocabulary")) {
                        for(const auto& token:command.at("vocabulary")) mask.push_back(frontier.accepts(token_bytes(token)));
                    } else {
                        if(vocabulary.empty()) error("INVALID_REQUEST","Register a vocabulary before requesting a mask");
                        mask=frontier.mask(*vocabulary_trie);
                    }
                    std::cout<<J{{"status","stream_mask"},{"allowed",mask},{"can_finish",frontier.complete()},
                        {"completion_token_upper_bound",vocabulary_trie && vocabulary_trie->byte_coverage()==256 && frontier.remaining_byte_allowance()<SIZE_MAX
                            ?J(frontier.remaining_byte_allowance()+1):J(nullptr)}}.dump()<<'\n'<<std::flush;
                } else if(operation=="accept") {
                    if(!frontier.accept(token_bytes(command.at("bytes"))))
                        error("MODEL_OUTPUT_INVALID","Token leaves the feasible JSON frontier");
                    std::cout<<frontier.event().dump()<<'\n'<<std::flush;
                } else if(operation=="domains") {
                    std::cout<<J{{"status","stream_domains"},{"domains",frontier.domain_manifest()}}.dump()<<'\n'<<std::flush;
                } else if(operation=="finish") {
                    if(!frontier.complete()) error("MODEL_OUTPUT_INCOMPLETE","JSON frontier cannot finish");
                    auto wire=frontier.finish();
                    std::cout<<"{\"status\":\"success\",\"value\":"<<compact_stream_response_value(wire)<<",\"json_text\":"<<J(wire).dump()<<",\"output_bytes\":"<<wire.size()<<"}\n";
                    return 0;
                } else error("INVALID_REQUEST","Unknown stream operation");
            }
            error("INPUT_ERROR","Stream closed before completion");
        }
        std::string value=ex.run(a.at("plan"),budget,"");
        if(!interactive && ex.used!=answers.size()) error("MODEL_OUTPUT_INVALID","Unused responses");
        std::cout<<"{\"status\":\"success\",\"value\":"<<compact_stream_response_value(value)<<",\"output_bytes\":"<<value.size();
        if(expose_prefix) std::cout<<",\"json_text\":"<<J(value).dump();
        std::cout<<"}\n";
    } catch(const Stop& s) { std::cout<<s.response.dump()<<'\n'; return s.response.at("status")=="need_input"?2:1;
    } catch(const StreamUnsupported& e) { std::cout<<J{{"status","error"},{"code","STREAM_OPERATOR_UNSUPPORTED"},{"phase","stream_setup"},{"message",e.what()}}.dump()<<'\n'; return 1;
    } catch(const std::exception& e) { std::cout<<J{{"status","error"},{"code","INVALID_ARTIFACT"},{"message",e.what()}}.dump()<<'\n'; return 1; }
}
