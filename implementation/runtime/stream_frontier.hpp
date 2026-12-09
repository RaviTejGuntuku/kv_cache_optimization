#pragma once
#include <deque>
#include <map>
#include <set>
#include <variant>
#include <memory>
#include <functional>
#include "table_dfa.hpp"
#include "string_length_dfa.hpp"
#include "number_mask.hpp"
#include "integer_mask.hpp"

struct StreamUnsupported : std::invalid_argument {
    explicit StreamUnsupported(const std::string& operation):std::invalid_argument(operation) {}
};

// Registered once per tokenizer. Empty tokens have no terminal and cannot make
// a non-EOS decode step without consuming document bytes.
struct StreamVocabulary {
    struct Node {
        std::vector<std::pair<unsigned char,size_t>> children;
        std::vector<size_t> tokens;
    };
    std::vector<Node> nodes{1};
    size_t size=0;
    std::array<int64_t,256> byte_tokens;
    explicit StreamVocabulary(const std::vector<std::vector<unsigned char>>& vocabulary,const std::vector<size_t>& eos={}):size(vocabulary.size()) {
        byte_tokens.fill(-1);
        for(size_t token=0;token<vocabulary.size();++token) {
            const auto& bytes=vocabulary[token];if(bytes.empty() || std::find(eos.begin(),eos.end(),token)!=eos.end()) continue;
            if(bytes.size()==1 && byte_tokens[bytes[0]]<0 && std::find(eos.begin(),eos.end(),token)==eos.end()) byte_tokens[bytes[0]]=static_cast<int64_t>(token);
            size_t node=0;
            for(unsigned char byte:bytes) {
                size_t next=SIZE_MAX;
                for(auto [label,child]:nodes[node].children) if(label==byte) {next=child;break;}
                if(next==SIZE_MAX) {next=nodes.size();nodes[node].children.push_back({byte,next});nodes.emplace_back();}
                node=next;
            }
            nodes[node].tokens.push_back(token);
        }
    }
    bool matches(size_t token,const std::vector<unsigned char>& bytes) const {
        if(bytes.empty()) return false;
        size_t node=0;
        for(auto byte:bytes) {
            size_t next=SIZE_MAX;
            for(auto [label,child]:nodes[node].children) if(label==byte) {next=child;break;}
            if(next==SIZE_MAX) return false;
            node=next;
        }
        return std::find(nodes[node].tokens.begin(),nodes[node].tokens.end(),token)!=nodes[node].tokens.end();
    }
    size_t byte_coverage() const {return std::count_if(byte_tokens.begin(),byte_tokens.end(),[](auto token){return token>=0;});}
};

// An opt-in byte frontier over constructor continuations. Epsilon alternatives
// stay live until actual document bytes distinguish them; no model-facing index
// decisions or replay of prior execution is involved.
class StreamFrontier {
    using Json=nlohmann::ordered_json;
    struct Plan { const Json* node; bool fragment=false; size_t scope=0; };
    struct Emit { std::string bytes; size_t offset=0; bool forceable=true; };
    static bool whitespace(unsigned char c) {return c==' ' || c=='\t' || c=='\n' || c=='\r';}
    static bool boundary(const Emit& e) {
        bool quoted=false,escaped=false;
        for(size_t i=0;i<e.offset;++i) {
            char c=e.bytes[i];
            if(quoted) {if(escaped) escaped=false;else if(c=='\\') escaped=true;else if(c=='"') quoted=false;}
            else if(c=='"') quoted=true;
        }
        if(quoted) return false;
        if(e.offset==0) return true;
        auto punctuation=[](char c){return c=='{' || c=='}' || c=='[' || c==']' || c==',' || c==':';};
        return punctuation(e.bytes[e.offset-1]) || e.bytes[e.offset-1]=='"' || punctuation(e.bytes[e.offset]);
    }
    struct Domain {
        size_t id,state=0,used=0,maximum=0;
        std::shared_ptr<const std::vector<std::string>> excluded{};
    };
    struct OpenObject {
        const Json* node; size_t scope;
        std::shared_ptr<const std::vector<std::string>> excluded{};
    };
    struct OpenKey { OpenObject object; size_t start; };
    struct Dictionary {
        const Json* node; size_t scope,required_index=0,count=0;
        std::shared_ptr<const std::vector<std::string>> excluded;
        std::vector<std::pair<size_t,size_t>> used;
    };
    struct DictionaryKey { Dictionary object; size_t domain,start; };
    struct Array { const Json* node; size_t index=0; };
    struct FiniteArray {
        const Json* node; size_t index=0,matched=0;
        std::vector<bool> used;
    };
    struct DistinctArray {
        const Json* node; size_t index=0,matched=0;
        std::shared_ptr<const std::vector<std::string>> excluded;
        std::vector<std::pair<bool,size_t>> used;
    };
    struct DistinctItem { DistinctArray array; bool matching; size_t start; };
    struct PartitionedArray { const Json* node; size_t index=0,matched=0; };
    struct Object {
        const Json* node; size_t index=0,scope=0;
        std::vector<bool> required,omitted;
    };
    struct PopObject {};
    struct PopJsonDepth {};
    struct Limit { size_t start,maximum; };
    using Frame=std::variant<Plan,Emit,Domain,Array,FiniteArray,PartitionedArray,DistinctArray,DistinctItem,Object,OpenObject,OpenKey,Dictionary,DictionaryKey,PopObject,PopJsonDepth,Limit>;
    struct State { std::vector<Frame> stack; std::vector<size_t> objects; size_t json_depth=0; };
    const Json& artifact;
    size_t maximum;
    std::string output;
    std::vector<State> live;
    struct Program {
        std::vector<TableDfa> domains;
        std::map<const Json*,size_t> domain_ids;
        std::map<const Json*,std::string> node_ids;
        Json domain_specs=Json::array();
        Json json_plans=Json::array();
        bool needs_json=false;
        std::map<const Json*,size_t> key_domains;
        std::map<size_t,std::vector<std::vector<size_t>>> suffix_capacity;
    };
    std::shared_ptr<Program> program=std::make_shared<Program>();
    static size_t add(size_t a,size_t b) {
        return a>SIZE_MAX-b?SIZE_MAX:a+b;
    }
    static std::string op(const Json& p) { return p.at("op").get<std::string>(); }
    static size_t min(const Json& p) { return p.at("min_bytes").get<size_t>(); }
    static bool terminal(const State& s) { return s.stack.empty(); }
    static void push(State& s,std::string text) {
        if(!text.empty()) s.stack.push_back(Emit{std::move(text)});
    }
    static size_t item_min(const Json& p,size_t index) {
        if(op(p)=="tuple") {
            const auto& prefix=p.at("prefix");
            return min(index<prefix.size()?prefix[index]:p.at("tail"));
        }
        return min(p.at("item"));
    }
    static const Json& item(const Json& p,size_t index) {
        if(op(p)=="tuple") return index<p.at("prefix").size()?p.at("prefix")[index]:p.at("tail");
        return p.at("item");
    }
    void prepare_capacity(size_t id,size_t limit,size_t saturation) {
        const auto& dfa=program->domains.at(id);
        auto& counts=program->suffix_capacity[id];
        counts.assign(dfa.transitions.size(),std::vector<size_t>(limit+1));
        for(size_t bytes=0;bytes<=limit;++bytes) for(size_t q=0;q<counts.size();++q) {
            size_t total=dfa.accepting[q]?1:0;
            if(bytes) for(int next:dfa.transitions[q]) if(next>=0)
                total=std::min(saturation,add(total,counts[next][bytes-1]));
            counts[q][bytes]=total;
        }
    }
    size_t domain_min(const Domain& domain) const {
        int distance=program->domains.at(domain.id).distance.at(domain.state);
        if(distance<0 || domain.used>domain.maximum) return SIZE_MAX;
        if(!domain.excluded || domain.excluded->empty()) return static_cast<size_t>(distance);
        const auto& capacities=program->suffix_capacity.at(domain.id).at(domain.state);
        const auto prefix=output.substr(output.size()-domain.used);
        std::vector<size_t> blocked;
        for(const auto& word:*domain.excluded)
            if(word.starts_with(prefix) && program->domains.at(domain.id).accepts(word))
                blocked.push_back(word.size()-prefix.size());
        std::sort(blocked.begin(),blocked.end());
        size_t limit=std::min(domain.maximum-domain.used,capacities.size()-1);
        for(size_t bytes=static_cast<size_t>(distance);bytes<=limit;++bytes) {
            size_t removed=std::upper_bound(blocked.begin(),blocked.end(),bytes)-blocked.begin();
            if(capacities[bytes]>removed) return bytes;
        }
        return SIZE_MAX;
    }
    bool domain_terminal(const Domain& domain) const {
        if(!program->domains.at(domain.id).accepting.at(domain.state)) return false;
        if(!domain.excluded) return true;
        const auto wire=output.substr(output.size()-domain.used);
        return std::find(domain.excluded->begin(),domain.excluded->end(),wire)==domain.excluded->end();
    }
    size_t dictionary_min(const Dictionary& frame,const State& state) const {
        const auto& p=*frame.node;
        size_t lower=0,upper=maximum;
        if(p.contains("property_counts") && !p.at("property_counts").is_null()) {
            lower=p.at("property_counts").at("minimum").get<size_t>();
            upper=p.at("property_counts").at("maximum").get<size_t>();
        }
        if(p.contains("completion_max_properties")) upper=std::min(upper,p.at("completion_max_properties").get<size_t>());
        if(frame.count>upper) return SIZE_MAX;
        const auto required=p.value("required_keys",Json::array());
        size_t remaining=required.size()-frame.required_index;
        size_t need=lower>frame.count+remaining?lower-frame.count-remaining:0;
        if(remaining+need>upper-frame.count) return SIZE_MAX;
        size_t total=0;
        const auto& domains=p.at("domains");
        for(size_t i=frame.required_index;i<required.size();++i) {
            const auto& entry=required[i];
            total=add(total,entry.at("key").dump().size()+1+min(domains.at(entry.at("domain").get<size_t>()).at("value")));
        }
        std::map<size_t,size_t> costs;
        if(need) for(size_t i=0;i<domains.size();++i) {
            size_t id=program->key_domains.at(&domains[i]);const auto& capacity=program->suffix_capacity.at(id).at(0);
            size_t previous=0;
            for(size_t length=0;length<capacity.size();++length) {
                // Tables saturate cumulative counts. Once saturated, this
                // length alone already exceeds the maximum needed population.
                size_t count=capacity[length]-previous;previous=capacity[length];
                for(const auto& entry:required) if(entry.at("domain").get<size_t>()==i && entry.at("key").dump().size()==length) {if(count) --count;}
                for(auto [domain,size]:frame.used) if(domain==i && size==length) {if(count) --count;}
                size_t cost=length+1+min(domains[i].at("value"));costs[cost]=add(costs[cost],count);
            }
        }
        size_t needed=need;
        for(auto [cost,count]:costs) {
            size_t take=std::min(count,needed);
            for(size_t i=0;i<take;++i) total=add(total,cost);
            needed-=take;if(!needed) break;
        }
        if(needed) return SIZE_MAX;
        size_t fields=remaining+need;
        return add(total,fields?fields-1+(state.objects.at(frame.scope)?1:0):0);
    }
    size_t dictionary_after_key_min(const DictionaryKey& key,size_t length,const State& state) const {
        Dictionary after=key.object;++after.count;after.used.push_back({key.domain,length});
        State future=state;++future.objects.at(after.scope);
        return add(1+min(after.node->at("domains").at(key.domain).at("value")),dictionary_min(after,future));
    }
    size_t dictionary_key_min(const DictionaryKey& key,const Domain& domain,const State& state) const {
        const auto& counts=program->suffix_capacity.at(domain.id).at(domain.state);
        const auto prefix=output.substr(output.size()-domain.used);
        std::vector<size_t> blocked;
        for(const auto& word:*domain.excluded)
            if(word.starts_with(prefix) && program->domains.at(domain.id).accepts(word)) blocked.push_back(word.size()-prefix.size());
        size_t best=SIZE_MAX,previous=0;
        size_t limit=std::min(domain.maximum-domain.used,counts.size()-1);
        for(size_t length=0;length<=limit && length<best;++length) {
            size_t capacity=counts[length]-previous;previous=counts[length];
            size_t excluded=std::count(blocked.begin(),blocked.end(),length);
            if(capacity>excluded)
                best=std::min(best,add(length,dictionary_after_key_min(key,domain.used+length,state)));
        }
        return best;
    }
    size_t finite_array_min(const FiniteArray& frame) const {
        const auto& p=*frame.node;const bool unique=op(p)=="unique_array";
        size_t lower=p.at("min_items").get<size_t>(),upper=p.at("max_items").is_null()?maximum:p.at("max_items").get<size_t>();
        size_t low=p.at("min_contains").get<size_t>(),high=p.at("max_contains").get<size_t>();
        if(frame.index>upper || frame.matched>high) return SIZE_MAX;
        size_t need_match=low>frame.matched?low-frame.matched:0;
        size_t count=std::max(lower>frame.index?lower-frame.index:0,need_match);
        if(count>upper-frame.index) return SIZE_MAX;
        std::vector<size_t> matching,other;
        for(size_t i=0;i<p.at("values").size();++i) if(!unique || !frame.used[i])
            (p.at("matching")[i].get<bool>()?matching:other).push_back(p.at("values")[i].dump().size());
        std::sort(matching.begin(),matching.end());std::sort(other.begin(),other.end());
        auto cost=[&](const std::vector<size_t>& group,size_t n) {
            if(!n) return size_t{0};
            if(group.empty() || (unique && n>group.size())) return SIZE_MAX;
            size_t total=0;for(size_t i=0;i<n;++i) total=add(total,group[unique?i:0]);return total;
        };
        size_t best=SIZE_MAX;
        for(size_t k=need_match;k<=std::min(count,high-frame.matched);++k)
            best=std::min(best,add(cost(matching,k),cost(other,count-k)));
        return add(best,1+(count?count-1+(frame.index?1:0):0));
    }
    size_t partitioned_array_min(const PartitionedArray& frame) const {
        const auto& p=*frame.node;
        size_t lower=p.at("min_items").get<size_t>(),upper=p.at("max_items").is_null()?maximum:p.at("max_items").get<size_t>();
        size_t low=p.at("min_contains").get<size_t>(),high=p.at("max_contains").get<size_t>();
        if(frame.index>upper || frame.matched>high) return SIZE_MAX;
        size_t needed=low>frame.matched?low-frame.matched:0;
        size_t count=std::max(lower>frame.index?lower-frame.index:0,needed);
        if(count>upper-frame.index) return SIZE_MAX;
        size_t matching=p.at("matching_item").is_null()?SIZE_MAX:min(p.at("matching_item"));
        size_t other=p.at("other_item").is_null()?SIZE_MAX:min(p.at("other_item"));
        size_t best=SIZE_MAX;
        for(size_t k=needed;k<=std::min(count,high-frame.matched);++k) {
            size_t cost=0;for(size_t i=0;i<k;++i) cost=add(cost,matching);
            for(size_t i=k;i<count;++i) cost=add(cost,other);
            best=std::min(best,cost);
        }
        return add(best,1+(count?count-1+(frame.index?1:0):0));
    }
    static const Json* distinct_group(const Json& p,bool matching) {
        if(op(p)=="distinct_array") return matching?nullptr:&p;
        const auto& group=p.at(matching?"matching_domain":"other_domain");
        return group.is_null()?nullptr:&group;
    }
    size_t distinct_array_min(const DistinctArray& frame) const {
        const auto& p=*frame.node;bool constrained=op(p)=="distinct_matching_array";
        size_t lower=p.at("min_items").get<size_t>(),upper=p.at("max_items").get<size_t>();
        size_t low=constrained?p.at("min_contains").get<size_t>():0,high=constrained?p.at("max_contains").get<size_t>():0;
        if(frame.index>upper || frame.matched>high) return SIZE_MAX;
        size_t needed=low>frame.matched?low-frame.matched:0;
        size_t count=std::max(lower>frame.index?lower-frame.index:0,needed);
        if(count>upper-frame.index) return SIZE_MAX;
        auto cost=[&](bool matching,size_t n) {
            if(!n) return size_t{0};
            const Json* group=distinct_group(p,matching);if(!group) return SIZE_MAX;
            const auto& counts=group->at("capacity_by_length");size_t total=0;
            for(size_t length=0;length<counts.size() && n;++length) {
                size_t capacity=counts[length].get<size_t>();
                for(auto [selected,used_length]:frame.used) if(selected==matching && used_length==length) {if(!capacity) return SIZE_MAX;--capacity;}
                size_t take=std::min(n,capacity);for(size_t i=0;i<take;++i) total=add(total,length);n-=take;
            }
            return n?SIZE_MAX:total;
        };
        size_t best=SIZE_MAX;
        for(size_t k=needed;k<=std::min(count,high-frame.matched);++k) best=std::min(best,add(cost(true,k),cost(false,count-k)));
        return add(best,1+(count?count-1+(frame.index?1:0):0));
    }
    size_t distinct_after_item_min(const DistinctItem& item,size_t length) const {
        DistinctArray after=item.array;++after.index;after.matched+=item.matching?1:0;after.used.push_back({item.matching,length});
        return distinct_array_min(after);
    }
    size_t distinct_item_min(const DistinctItem& item,const Domain& domain) const {
        const auto& counts=program->suffix_capacity.at(domain.id).at(domain.state);
        const auto prefix=output.substr(output.size()-domain.used);std::vector<size_t> blocked;
        for(const auto& word:*domain.excluded) if(word.starts_with(prefix) && program->domains.at(domain.id).accepts(word)) blocked.push_back(word.size()-prefix.size());
        size_t best=SIZE_MAX,previous=0,limit=std::min(domain.maximum-domain.used,counts.size()-1);
        for(size_t length=0;length<=limit && length<best;++length) {
            size_t capacity=counts[length]-previous;previous=counts[length];
            size_t excluded=std::count(blocked.begin(),blocked.end(),length);
            if(capacity>excluded) best=std::min(best,add(length,distinct_after_item_min(item,domain.used+length)));
        }
        return best;
    }
    size_t frame_min(const Frame& f,const State& s) const {
        return std::visit([&](const auto& frame)->size_t {
            using T=std::decay_t<decltype(frame)>;
            if constexpr(std::is_same_v<T,Emit>) return frame.bytes.size()-frame.offset;
            else if constexpr(std::is_same_v<T,Domain>) {
                return domain_min(frame);
            } else if constexpr(std::is_same_v<T,Plan>) {
                size_t n=min(*frame.node);
                return frame.fragment?(n>2?n-2+(s.objects.at(frame.scope)?1:0):0):n;
            } else if constexpr(std::is_same_v<T,Array>) {
                size_t total=1; // closing bracket
                size_t needed=frame.node->at("min_items").template get<size_t>();
                for(size_t i=frame.index;i<needed;++i) total=add(total,item_min(*frame.node,i)+(i?1:0));
                return total;
            } else if constexpr(std::is_same_v<T,FiniteArray>) return finite_array_min(frame);
            else if constexpr(std::is_same_v<T,PartitionedArray>) return partitioned_array_min(frame);
            else if constexpr(std::is_same_v<T,DistinctArray>) return distinct_array_min(frame);
            else if constexpr(std::is_same_v<T,DistinctItem>) return distinct_after_item_min(frame,output.size()-frame.start);
            else if constexpr(std::is_same_v<T,Object>) {
                if(op(*frame.node)=="counted_object") {
                    auto n=frame.node->at("completion_costs").at(frame.index).at(s.objects.at(frame.scope)).template get<int64_t>();
                    return n<0?SIZE_MAX:static_cast<size_t>(n);
                }
                size_t total=0;bool comma=s.objects.at(frame.scope);
                const auto& slots=frame.node->at("slots");
                for(size_t i=frame.index;i<slots.size();++i) if(frame.required[i]) {
                    total=add(total,slots[i].at("name").dump().size()+1+(comma?1:0));
                    total=add(total,min(slots[i].at("plan")));comma=true;
                }
                return total;
            } else if constexpr(std::is_same_v<T,OpenKey>) return 1+min(frame.object.node->at("additional_value"));
            else if constexpr(std::is_same_v<T,Dictionary>) return dictionary_min(frame,s);
            else if constexpr(std::is_same_v<T,DictionaryKey>) {
                return dictionary_after_key_min(frame,output.size()-frame.start,s);
            } else return 0;
        },f);
    }
    bool feasible(const State& s) const {
        size_t need=0;
        for(auto it=s.stack.rbegin();it!=s.stack.rend();++it) {
            if(const auto* limit=std::get_if<Limit>(&*it)) {
                size_t used=output.size()-limit->start;
                if(used>limit->maximum || need>limit->maximum-used) return false;
            } else if(const auto* domain=std::get_if<Domain>(&*it)) {
                size_t left=frame_min(*it,s);
                if(domain->used>domain->maximum || left>domain->maximum-domain->used) return false;
                auto following=std::next(it);
                if(following!=s.stack.rend() && std::holds_alternative<DictionaryKey>(*following)) {
                    need=add(need,dictionary_key_min(std::get<DictionaryKey>(*following),*domain,s));++it;
                } else if(following!=s.stack.rend() && std::holds_alternative<DistinctItem>(*following)) {
                    need=add(need,distinct_item_min(std::get<DistinctItem>(*following),*domain));++it;
                } else need=add(need,left);
            } else need=add(need,frame_min(*it,s));
        }
        return output.size()<=maximum && need<=maximum-output.size();
    }
    void preload(const Json& node,const std::string& path) {
        if(node.is_object() && node.contains("op") && node.contains("min_bytes")) {
            program->node_ids[&node]=path;
            std::string kind=op(node);
            if(kind=="json") program->needs_json=true;
            if(kind=="number_dfa" || kind=="string_dfa" || kind=="canonical_dfa" || kind=="string" || kind=="number") {
                Json spec;
                if(kind=="string") spec=string_length_dfa(node.at("min_chars").get<size_t>(),
                    node.at("max_chars").is_null()?SIZE_MAX:node.at("max_chars").get<size_t>(),node.value("completion_max_bytes",maximum));
                else if(kind=="number") {
                    bool integer=node.at("integer").get<bool>();
                    spec={{"transitions",Json::array()},{"accepting",Json::array()}};
                    for(size_t q=0;q<(integer?IntegerDfa::states:NumberDfa::states);++q) {
                        std::vector<int> row(256,-1);
                        for(size_t c=0;c<256;++c) {
                            size_t next=integer?IntegerDfa::step(q,static_cast<unsigned char>(c)):NumberDfa::step(q,static_cast<unsigned char>(c));
                            if(next!=NumberDfa::absent) row[c]=static_cast<int>(next);
                        }
                        spec["transitions"].push_back(row);spec["accepting"].push_back(integer?IntegerDfa::terminal(q):NumberDfa::terminal(q));
                    }
                } else spec=node;
                size_t id=program->domains.size();program->domain_ids[&node]=id;program->domains.emplace_back(spec);
                program->domain_specs.push_back(Json{{"id",id},{"node",path},{"transitions",spec.at("transitions")},{"accepting",spec.at("accepting")}});
            } else if(kind!="finite" && kind!="literal_choices" && kind!="object" && kind!="counted_object" && kind!="array" && kind!="tuple"
                    && kind!="unique_array" && kind!="matching_array" && kind!="dictionary" && kind!="json" && kind!="partitioned_array" && kind!="distinct_array" && kind!="distinct_matching_array"
                    && kind!="call" && kind!="union" && kind!="dispatch" && kind!="object_merge")
                throw StreamUnsupported(kind);
            if(kind=="object" && node.at("open").get<bool>()) {
                size_t limit=node.value("completion_max_key_bytes",maximum);
                Json spec=node.contains("completion_key_dfa")?node.at("completion_key_dfa"):string_length_dfa(0,SIZE_MAX,limit);
                size_t id=program->domains.size();program->key_domains[&node]=id;
                program->domains.emplace_back(spec);
                program->domain_specs.push_back(Json{{"id",id},{"node",path+"/@key"},{"transitions",spec.at("transitions")},{"accepting",spec.at("accepting")}});
                prepare_capacity(id,limit,add(maximum,node.at("declared_keys").size()+1));
            }
        }
        if(node.is_array()) {
            for(size_t i=0;i<node.size();++i) preload(node[i],path+"/"+std::to_string(i));
            return;
        }
        if(!node.is_object() || !node.contains("op")) return;
        auto kind=op(node);
        if(kind=="object" || kind=="counted_object") {
            const auto& slots=node.at("slots");
            for(size_t i=0;i<slots.size();++i) preload(slots[i].at("plan"),path+"/slots/"+std::to_string(i)+"/plan");
            if(kind=="object" && node.at("open").get<bool>()) preload(node.at("additional_value"),path+"/additional_value");
        } else if(kind=="union" || kind=="dispatch" || kind=="object_merge") {
            const std::string field=kind=="object_merge"?"parts":"branches";
            const auto& children=node.at(field);
            for(size_t i=0;i<children.size();++i) preload(children[i].at("plan"),path+"/"+field+"/"+std::to_string(i)+"/plan");
        } else if(kind=="dictionary") {
            const auto& domains=node.at("domains");
            size_t limit=node.value("completion_max_key_bytes",maximum);
            size_t saturation=add(maximum,node.value("required_keys",Json::array()).size()+1);
            for(size_t i=0;i<domains.size();++i) {
                const auto& domain=domains[i];size_t id=program->domains.size();program->key_domains[&domain]=id;
                program->domains.emplace_back(domain);
                program->domain_specs.push_back(Json{{"id",id},{"node",path+"/domains/"+std::to_string(i)+"/@key"},
                    {"transitions",domain.at("transitions")},{"accepting",domain.at("accepting")}});
                prepare_capacity(id,limit,saturation);
                preload(domain.at("value"),path+"/domains/"+std::to_string(i)+"/value");
            }
        } else if(kind=="distinct_array" || kind=="distinct_matching_array") {
            for(bool matching:{false,true}) if(const auto* group=distinct_group(node,matching)) {
                const auto& item=group->at("item");size_t id=program->domains.size();program->key_domains[&item]=id;
                program->domains.emplace_back(item);
                program->domain_specs.push_back(Json{{"id",id},{"node",path+(matching?"/@matching":"/@other")},
                    {"transitions",item.at("transitions")},{"accepting",item.at("accepting")}});
                prepare_capacity(id,item.at("max_bytes").get<size_t>(),add(maximum,1));
            }
        } else if(kind=="partitioned_array") {
            for(const auto* name:{"matching_item","other_item"}) if(!node.at(name).is_null()) preload(node.at(name),path+"/"+name);
        } else if(kind=="array") {
            if(!node.at("item").is_null()) preload(node.at("item"),path+"/item");
        } else if(kind=="tuple") {
            preload(node.at("prefix"),path+"/prefix");
            if(!node.at("tail").is_null()) preload(node.at("tail"),path+"/tail");
        }
    }
    std::string key(const State& s) const {
        std::string out=std::to_string(s.json_depth)+"|";
        for(size_t count:s.objects) out+=std::to_string(count)+",";out+='|';
        for(const auto& f:s.stack) std::visit([&](const auto& frame) {
            using T=std::decay_t<decltype(frame)>;
            out+=std::to_string(f.index())+":";
            if constexpr(std::is_same_v<T,Emit>) out+=Json(frame.bytes).dump()+":"+std::to_string(frame.offset)+":"+std::to_string(frame.forceable);
            else if constexpr(std::is_same_v<T,Domain>) {
                out+=std::to_string(frame.id)+":"+std::to_string(frame.state)+":"+std::to_string(frame.used)+":"+std::to_string(frame.maximum);
                if(frame.excluded) for(const auto& word:*frame.excluded) out+=Json(word).dump();
            }
            else if constexpr(std::is_same_v<T,Plan>) out+=program->node_ids.at(frame.node)+(frame.fragment?":f":":v")+":"+std::to_string(frame.scope);
            else if constexpr(std::is_same_v<T,Array>) out+=program->node_ids.at(frame.node)+":"+std::to_string(frame.index);
            else if constexpr(std::is_same_v<T,PartitionedArray>) out+=program->node_ids.at(frame.node)+":"+std::to_string(frame.index)+":"+std::to_string(frame.matched);
            else if constexpr(std::is_same_v<T,FiniteArray>) {
                out+=program->node_ids.at(frame.node)+":"+std::to_string(frame.index)+":"+std::to_string(frame.matched)+":";
                for(bool used:frame.used) out+=used?'1':'0';
            }
            else if constexpr(std::is_same_v<T,Object>) {
                out+=program->node_ids.at(frame.node)+":"+std::to_string(frame.index)+":"+std::to_string(frame.scope)+":";
                for(bool b:frame.required) out+=b?'1':'0';out+=':';
                for(bool b:frame.omitted) out+=b?'1':'0';
            } else if constexpr(std::is_same_v<T,OpenObject> || std::is_same_v<T,OpenKey>) {
                const OpenObject& object=[&]() -> const OpenObject& {if constexpr(std::is_same_v<T,OpenObject>) return frame; else return frame.object;}();
                out+=program->node_ids.at(object.node)+":"+std::to_string(object.scope)+":";
                for(const auto& word:*object.excluded) out+=Json(word).dump();
                if constexpr(std::is_same_v<T,OpenKey>) out+=":"+std::to_string(frame.start);
            } else if constexpr(std::is_same_v<T,Dictionary> || std::is_same_v<T,DictionaryKey>) {
                const Dictionary& object=[&]() -> const Dictionary& {if constexpr(std::is_same_v<T,Dictionary>) return frame; else return frame.object;}();
                out+=program->node_ids.at(object.node)+":"+std::to_string(object.scope)+":"+std::to_string(object.required_index)+":"+std::to_string(object.count);
                for(const auto& word:*object.excluded) out+=Json(word).dump();
                for(auto [domain,length]:object.used) out+=":"+std::to_string(domain)+","+std::to_string(length);
                if constexpr(std::is_same_v<T,DictionaryKey>) out+=":"+std::to_string(frame.domain)+":"+std::to_string(frame.start);
            } else if constexpr(std::is_same_v<T,DistinctArray> || std::is_same_v<T,DistinctItem>) {
                const DistinctArray& array=[&]() -> const DistinctArray& {if constexpr(std::is_same_v<T,DistinctArray>) return frame; else return frame.array;}();
                out+=program->node_ids.at(array.node)+":"+std::to_string(array.index)+":"+std::to_string(array.matched);
                for(const auto& word:*array.excluded) out+=Json(word).dump();
                for(auto [matching,length]:array.used) out+=":"+std::to_string(matching)+","+std::to_string(length);
                if constexpr(std::is_same_v<T,DistinctItem>) out+=":"+std::to_string(frame.matching)+":"+std::to_string(frame.start);
            } else if constexpr(std::is_same_v<T,Limit>) out+=std::to_string(frame.start)+":"+std::to_string(frame.maximum);
            out+=';';
        },f);
        return out;
    }
    void normalize() {
        std::deque<State> pending(live.begin(),live.end());live.clear();std::set<std::string> visited;
        while(!pending.empty()) {
            State s=std::move(pending.front());pending.pop_front();
            if(!feasible(s) || !visited.insert(key(s)).second) continue;
            if(terminal(s)) {live.push_back(std::move(s));continue;}
            Frame top=s.stack.back();s.stack.pop_back();
            if(const auto* emit=std::get_if<Emit>(&top)) {
                if(emit->offset==emit->bytes.size()) pending.push_back(std::move(s));
                else {s.stack.push_back(top);live.push_back(std::move(s));}
            } else if(const auto* domain=std::get_if<Domain>(&top)) {
                if(domain_terminal(*domain)) {
                    State finished=s;
                    if(!finished.stack.empty()) {
                        auto start=output.size()-domain->used;
                        if(auto* capture=std::get_if<OpenKey>(&finished.stack.back())) capture->start=start;
                        if(auto* capture=std::get_if<DictionaryKey>(&finished.stack.back())) capture->start=start;
                        if(auto* capture=std::get_if<DistinctItem>(&finished.stack.back())) capture->start=start;
                    }
                    pending.push_back(std::move(finished));
                }
                s.stack.push_back(top);live.push_back(std::move(s));
            } else if(std::holds_alternative<Limit>(top)) pending.push_back(std::move(s));
            else if(std::holds_alternative<PopObject>(top)) {s.objects.pop_back();pending.push_back(std::move(s));}
            else if(std::holds_alternative<PopJsonDepth>(top)) {--s.json_depth;pending.push_back(std::move(s));}
            else if(const auto* a=std::get_if<Array>(&top)) {
                const auto& p=*a->node;size_t lower=p.at("min_items").get<size_t>();
                size_t upper=p.at("max_items").is_null()?maximum:p.at("max_items").get<size_t>();
                if(a->index>=lower) {State end=s;push(end,"]");pending.push_back(std::move(end));}
                bool has_item=op(p)=="tuple"?(a->index<p.at("prefix").size() || !p.at("tail").is_null()):!p.at("item").is_null();
                if(a->index<upper && has_item) {
                    s.stack.push_back(Array{a->node,a->index+1});s.stack.push_back(Plan{&item(p,a->index)});
                    if(a->index) push(s,",");pending.push_back(std::move(s));
                }
            } else if(const auto* a=std::get_if<FiniteArray>(&top)) {
                const auto& p=*a->node;
                size_t lower=p.at("min_items").get<size_t>(),upper=p.at("max_items").is_null()?maximum:p.at("max_items").get<size_t>();
                size_t low=p.at("min_contains").get<size_t>(),high=p.at("max_contains").get<size_t>();
                if(a->index>=lower && a->matched>=low && a->matched<=high) {
                    State end=s;push(end,"]");pending.push_back(std::move(end));
                }
                if(a->index<upper) for(size_t i=0;i<p.at("values").size();++i) {
                    if(op(p)=="unique_array" && a->used[i]) continue;
                    FiniteArray next=*a;++next.index;next.matched+=p.at("matching")[i].get<bool>()?1:0;
                    next.used[i]=true;State selected=s;selected.stack.push_back(std::move(next));
                    push(selected,(a->index?",":"")+p.at("values")[i].dump());pending.push_back(std::move(selected));
                }
            } else if(const auto* a=std::get_if<PartitionedArray>(&top)) {
                const auto& p=*a->node;
                size_t lower=p.at("min_items").get<size_t>(),upper=p.at("max_items").is_null()?maximum:p.at("max_items").get<size_t>();
                size_t low=p.at("min_contains").get<size_t>(),high=p.at("max_contains").get<size_t>();
                if(a->index>=lower && a->matched>=low && a->matched<=high) {
                    State end=s;push(end,"]");pending.push_back(std::move(end));
                }
                if(a->index<upper) for(bool matching:{false,true}) {
                    const auto& item=p.at(matching?"matching_item":"other_item");if(item.is_null()) continue;
                    State next=s;next.stack.push_back(PartitionedArray{&p,a->index+1,a->matched+(matching?1:0)});
                    next.stack.push_back(Plan{&item});if(a->index) push(next,",");pending.push_back(std::move(next));
                }
            } else if(const auto* a=std::get_if<DistinctArray>(&top)) {
                const auto& p=*a->node;bool constrained=op(p)=="distinct_matching_array";
                size_t lower=p.at("min_items").get<size_t>(),upper=p.at("max_items").get<size_t>();
                size_t low=constrained?p.at("min_contains").get<size_t>():0,high=constrained?p.at("max_contains").get<size_t>():0;
                if(a->index>=lower && a->matched>=low && a->matched<=high) {State end=s;push(end,"]");pending.push_back(std::move(end));}
                if(a->index<upper) for(bool matching:{false,true}) if(const auto* group=distinct_group(p,matching)) {
                    const auto& item=group->at("item");State next=s;size_t comma=a->index?1:0;
                    next.stack.push_back(DistinctItem{*a,matching,output.size()+comma});
                    next.stack.push_back(Domain{program->key_domains.at(&item),0,0,item.at("max_bytes").get<size_t>(),a->excluded});
                    if(comma) push(next,",");pending.push_back(std::move(next));
                }
            } else if(const auto* item=std::get_if<DistinctItem>(&top)) {
                auto wire=output.substr(item->start);DistinctArray next=item->array;++next.index;next.matched+=item->matching?1:0;
                next.used.push_back({item->matching,wire.size()});auto excluded=std::make_shared<std::vector<std::string>>(*next.excluded);
                excluded->push_back(wire);next.excluded=excluded;s.stack.push_back(std::move(next));pending.push_back(std::move(s));
            } else if(const auto* o=std::get_if<Object>(&top)) {
                const auto& slots=o->node->at("slots");
                if(o->index==slots.size()) {
                    if(op(*o->node)=="object" && o->node->at("open").get<bool>()) {
                        auto excluded=std::make_shared<std::vector<std::string>>();
                        for(const auto& name:o->node->at("declared_keys")) excluded->push_back(name.dump());
                        s.stack.push_back(OpenObject{o->node,o->scope,excluded});
                    }
                    pending.push_back(std::move(s));continue;
                }
                const auto& slot=slots[o->index];Object next=*o;++next.index;
                if(!o->required[o->index]) {
                    State omitted=s;Object skipped=next;skipped.omitted[o->index]=true;
                    omitted.stack.push_back(std::move(skipped));pending.push_back(std::move(omitted));
                }
                bool compatible=true;
                if(slot.contains("requires")) for(const auto& j:slot.at("requires")) {
                    size_t index=j.get<size_t>();if(next.omitted[index]) compatible=false;next.required[index]=true;
                }
                if(compatible) {
                    std::string name=(s.objects.at(o->scope)?",":"")+slot.at("name").dump()+":";
                    ++s.objects.at(o->scope);s.stack.push_back(std::move(next));s.stack.push_back(Plan{&slot.at("plan")});
                    push(s,name);pending.push_back(std::move(s));
                }
            } else if(const auto* object=std::get_if<OpenObject>(&top)) {
                pending.push_back(s); // Finishing adds no key; enclosing frame emits }.
                const auto& p=*object->node;
                size_t count=s.objects.at(object->scope);
                if(!p.contains("completion_max_properties") || count<p.at("completion_max_properties").get<size_t>()) {
                    size_t comma=count?1:0;
                    s.stack.push_back(OpenKey{*object,output.size()+comma});
                    s.stack.push_back(Domain{program->key_domains.at(&p),0,0,p.value("completion_max_key_bytes",maximum),object->excluded});
                    if(comma) push(s,",");pending.push_back(std::move(s));
                }
            } else if(const auto* key=std::get_if<OpenKey>(&top)) {
                const auto wire=output.substr(key->start);
                auto excluded=std::make_shared<std::vector<std::string>>(*key->object.excluded);excluded->push_back(wire);
                OpenObject next=key->object;next.excluded=excluded;++s.objects.at(next.scope);
                s.stack.push_back(next);s.stack.push_back(Plan{&next.node->at("additional_value")});push(s,":");pending.push_back(std::move(s));
            } else if(const auto* dictionary=std::get_if<Dictionary>(&top)) {
                const auto& p=*dictionary->node;const auto required=p.value("required_keys",Json::array());
                const auto& domains=p.at("domains");
                if(dictionary->required_index<required.size()) {
                    const auto& entry=required[dictionary->required_index];Dictionary next=*dictionary;++next.required_index;++next.count;
                    std::string wire=(s.objects.at(next.scope)?",":"")+entry.at("key").dump()+":";++s.objects.at(next.scope);
                    s.stack.push_back(std::move(next));s.stack.push_back(Plan{&domains.at(entry.at("domain").get<size_t>()).at("value")});push(s,wire);
                    pending.push_back(std::move(s));
                } else {
                    size_t lower=0,upper=p.value("completion_max_properties",maximum);
                    if(p.contains("property_counts") && !p.at("property_counts").is_null()) {
                        lower=p.at("property_counts").at("minimum").get<size_t>();upper=std::min(upper,p.at("property_counts").at("maximum").get<size_t>());
                    }
                    if(dictionary->count>=lower) pending.push_back(s);
                    if(dictionary->count<upper) for(size_t i=0;i<domains.size();++i) {
                        State next=s;size_t comma=s.objects.at(dictionary->scope)?1:0;
                        next.stack.push_back(DictionaryKey{*dictionary,i,output.size()+comma});
                        next.stack.push_back(Domain{program->key_domains.at(&domains[i]),0,0,p.value("completion_max_key_bytes",maximum),dictionary->excluded});
                        if(comma) push(next,",");pending.push_back(std::move(next));
                    }
                }
            } else if(const auto* key=std::get_if<DictionaryKey>(&top)) {
                const auto wire=output.substr(key->start);
                Dictionary next=key->object;++next.count;next.used.push_back({key->domain,wire.size()});
                auto excluded=std::make_shared<std::vector<std::string>>(*next.excluded);excluded->push_back(wire);next.excluded=excluded;
                ++s.objects.at(next.scope);s.stack.push_back(next);
                s.stack.push_back(Plan{&next.node->at("domains").at(key->domain).at("value")});push(s,":");pending.push_back(std::move(s));
            } else {
                const auto& frame=std::get<Plan>(top);const auto& p=*frame.node;std::string kind=op(p);
                if(p.contains("completion_max_bytes")) s.stack.push_back(Limit{output.size(),p.at("completion_max_bytes").get<size_t>()});
                if(kind=="json") {
                    for(size_t i=0;i<program->json_plans.size();++i) {
                        const bool container=i>=4;
                        if(container && s.json_depth>=artifact.at("max_unconstrained_nesting").get<size_t>()) continue;
                        State alternative=s;
                        if(container) {++alternative.json_depth;alternative.stack.push_back(PopJsonDepth{});}
                        alternative.stack.push_back(Plan{&program->json_plans[i]});pending.push_back(std::move(alternative));
                    }
                } else if(program->domain_ids.contains(&p)) {
                    size_t cap=maximum;
                    if(p.contains("max_bytes") && !p.at("max_bytes").is_null()) cap=std::min(cap,p.at("max_bytes").get<size_t>());
                    s.stack.push_back(Domain{program->domain_ids.at(&p),0,0,cap});pending.push_back(std::move(s));
                } else if(kind=="finite" || kind=="literal_choices") {
                    const auto& values=p.at(kind=="finite"?"values":"wires");
                    for(const auto& value:values) {
                        std::string wire=kind=="finite"?value.dump():value.get<std::string>();State alternative=s;
                        if(frame.fragment) {
                            if(wire.size()<2 || wire.front()!='{' || wire.back()!='}') throw std::invalid_argument("STREAM_FRAGMENT_NOT_OBJECT");
                            wire=wire.substr(1,wire.size()-2);
                            if(!wire.empty()) {if(alternative.objects.at(frame.scope)) wire=","+wire;++alternative.objects.at(frame.scope);}
                        }
                        push(alternative,wire);pending.push_back(std::move(alternative));
                    }
                } else if(kind=="union" || kind=="dispatch") {
                    for(const auto& branch:p.at("branches")) {State alternative=s;alternative.stack.push_back(Plan{&branch.at("plan"),frame.fragment,frame.scope});pending.push_back(std::move(alternative));}
                } else if(kind=="call") {
                    s.stack.push_back(Plan{&artifact.at("procedures").at(p.at("procedure").get<size_t>()),frame.fragment,frame.scope});pending.push_back(std::move(s));
                } else if(kind=="array" || kind=="tuple") {
                    s.stack.push_back(Array{&p});push(s,"[");pending.push_back(std::move(s));
                } else if(kind=="unique_array" || kind=="matching_array") {
                    s.stack.push_back(FiniteArray{&p,0,0,std::vector<bool>(p.at("values").size(),false)});
                    push(s,"[");pending.push_back(std::move(s));
                } else if(kind=="distinct_array" || kind=="distinct_matching_array") {
                    s.stack.push_back(DistinctArray{&p,0,0,std::make_shared<const std::vector<std::string>>(),{}});
                    push(s,"[");pending.push_back(std::move(s));
                } else if(kind=="partitioned_array") {
                    s.stack.push_back(PartitionedArray{&p});push(s,"[");pending.push_back(std::move(s));
                } else if(kind=="dictionary") {
                    if(!frame.fragment) {s.objects.push_back(false);s.stack.push_back(PopObject{});push(s,"}");}
                    auto excluded=std::make_shared<std::vector<std::string>>();
                    for(const auto& entry:p.value("required_keys",Json::array())) excluded->push_back(entry.at("key").dump());
                    s.stack.push_back(Dictionary{&p,frame.fragment?frame.scope:s.objects.size()-1,0,0,excluded,{}});
                    if(!frame.fragment) push(s,"{");pending.push_back(std::move(s));
                } else if(kind=="object" || kind=="counted_object" || kind=="object_merge") {
                    if(!frame.fragment) {s.objects.push_back(false);s.stack.push_back(PopObject{});push(s,"}");}
                    if(kind=="object" || kind=="counted_object") {
                        Object object{&p,0,frame.fragment?frame.scope:s.objects.size()-1,{},std::vector<bool>(p.at("slots").size(),false)};
                        for(const auto& slot:p.at("slots")) object.required.push_back(slot.at("required").get<bool>());
                        s.stack.push_back(std::move(object));
                    } else {
                        const auto& parts=p.at("parts");
                        for(size_t i=parts.size();i-->0;) s.stack.push_back(Plan{&parts[i].at("plan"),true,frame.fragment?frame.scope:s.objects.size()-1});
                    }
                    if(!frame.fragment) push(s,"{");pending.push_back(std::move(s));
                }
            }
        }
    }
    bool byte(unsigned char c) {
        std::vector<State> next;
        for(auto state:live) {
            if(state.stack.empty()) continue;
            if(auto* emit=std::get_if<Emit>(&state.stack.back())) {
                if(whitespace(c) && boundary(*emit)) {}
                else {if(static_cast<unsigned char>(emit->bytes[emit->offset])!=c) continue;++emit->offset;}
                emit->forceable=false;
            } else if(auto* domain=std::get_if<Domain>(&state.stack.back())) {
                if(domain->used==0 && whitespace(c)) {next.push_back(std::move(state));continue;}
                int q=program->domains[domain->id].transitions[domain->state][c];
                if(q<0 || domain->used==domain->maximum) continue;
                domain->state=static_cast<size_t>(q);++domain->used;
            } else throw std::logic_error("STREAM_FRONTIER_NOT_NORMALIZED");
            next.push_back(std::move(state));
        }
        output+=static_cast<char>(c);live=std::move(next);normalize();return !live.empty();
    }
public:
    explicit StreamFrontier(const Json& prepared):artifact(prepared),maximum(prepared.at("max_output_bytes").get<size_t>()) {
        preload(artifact.at("plan"),"/plan");preload(artifact.at("procedures"),"/procedures");
        if(program->needs_json) program->json_plans=Json::array({artifact.at("unconstrained_number"),
            Json{{"op","string"},{"min_chars",0},{"max_chars",nullptr},{"min_bytes",2}},
            Json{{"op","finite"},{"values",Json::array({false,true})},{"min_bytes",4}},
            Json{{"op","finite"},{"values",Json::array({nullptr})},{"min_bytes",4}},
            Json{{"op","array"},{"min_items",0},{"max_items",nullptr},{"item",Json{{"op","json"},{"min_bytes",1}}},{"min_bytes",2}},
            Json{{"op","object"},{"slots",Json::array()},{"open",true},{"declared_keys",Json::array()},
                {"additional_value",Json{{"op","json"},{"min_bytes",1}}},{"min_bytes",2}}
        });
        if(program->needs_json) preload(program->json_plans,"/@json");
        State initial;initial.stack.push_back(Plan{&artifact.at("plan")});live.push_back(std::move(initial));normalize();
        if(live.empty()) throw std::invalid_argument("STREAM_INFEASIBLE_ARTIFACT");
    }
    const Json& domain_manifest() const {return program->domain_specs;}
    bool complete() const {return std::any_of(live.begin(),live.end(),terminal);}
    std::vector<unsigned char> bytes() const {return {output.begin(),output.end()};}
    bool accepts(const std::vector<unsigned char>& token) const {
        if(token.empty()) return false;
        auto copy=*this;for(unsigned char c:token) if(!copy.byte(c)) return false;return true;
    }
    std::vector<bool> mask(const StreamVocabulary& vocabulary,size_t remaining_tokens=SIZE_MAX) const {
        std::vector<bool> allowed(vocabulary.size,false);
        std::function<void(size_t,const StreamFrontier&)> visit=[&](size_t node,const StreamFrontier& state) {
            // A non-EOS token consumes one slot. Reserve a constructive
            // single-byte-token suffix plus EOS; this is sufficient, not an
            // exact shortest-token oracle for a compound constructor.
            if(!vocabulary.nodes[node].tokens.empty() && (remaining_tokens==SIZE_MAX ||
               (remaining_tokens>1 && state.minimum_completion_bytes()<remaining_tokens-1)))
                for(size_t token:vocabulary.nodes[node].tokens) allowed[token]=true;
            for(auto [label,child]:vocabulary.nodes[node].children) {
                auto next=state;
                if(next.byte(label)) visit(child,next);
            }
        };
        visit(0,*this);return allowed;
    }
    bool restrict_budget(size_t budget) {
        maximum=std::min(maximum,budget);normalize();return !live.empty();
    }
    size_t remaining_byte_allowance() const {return maximum-output.size();}
    bool accept(const std::vector<unsigned char>& token) {
        if(!accepts(token)) return false;
        for(unsigned char c:token) byte(c);return true;
    }
    size_t minimum_completion_bytes() const {
        size_t best=SIZE_MAX;
        for(const auto& state:live) {
            size_t total=0;
            for(auto it=state.stack.rbegin();it!=state.stack.rend();++it) {
                auto following=std::next(it);
                if(std::holds_alternative<Domain>(*it) && following!=state.stack.rend() && std::holds_alternative<DictionaryKey>(*following)) {
                    total=add(total,dictionary_key_min(std::get<DictionaryKey>(*following),std::get<Domain>(*it),state));++it;
                } else if(std::holds_alternative<Domain>(*it) && following!=state.stack.rend() && std::holds_alternative<DistinctItem>(*following)) {
                    total=add(total,distinct_item_min(std::get<DistinctItem>(*following),std::get<Domain>(*it)));++it;
                } else total=add(total,frame_min(*it,state));
            }
            best=std::min(best,total);
        }
        return best;
    }
    Json event() {
        // Only complete identical spans are deterministic. Never inject a DFA
        // prefix: its last byte can share a tokenizer token with the model choice.
        while(!complete()) {
            std::string span;bool force=true,first=true;
            for(const auto& state:live) {
                const auto* emit=state.stack.empty()?nullptr:std::get_if<Emit>(&state.stack.back());
                if(!emit || !emit->forceable) {force=false;break;}
                auto remaining=emit->bytes.substr(emit->offset);
                if(first) {span=remaining;first=false;} else if(span!=remaining) {force=false;break;}
            }
            if(!force || span.empty()) {
                for(auto& state:live) if(!state.stack.empty())
                    if(auto* emit=std::get_if<Emit>(&state.stack.back())) emit->forceable=false;
                break;
            }
            for(unsigned char c:span) if(!byte(c)) throw std::logic_error("STREAM_FORCED_SPAN_INVALID");
        }
        std::vector<unsigned> allowed;
        for(unsigned c=0;c<256;++c) if(accepts({static_cast<unsigned char>(c)})) allowed.push_back(c);
        return Json{{"status","need_stream_input"},{"protocol","json-byte-frontier-v1"},{"prefix_bytes",bytes()},{"allowed_bytes",allowed},
            {"can_finish",complete()},{"minimum_completion_bytes",minimum_completion_bytes()},{"live_continuations",live.size()}};
    }
    std::string finish() const {
        if(!complete()) throw std::invalid_argument("STREAM_INCOMPLETE");return output;
    }
};
