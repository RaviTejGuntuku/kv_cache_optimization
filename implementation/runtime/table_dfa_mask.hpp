#pragma once
#include "table_dfa.hpp"
#include <set>
#include <limits>
#include <tuple>
#include <functional>

// Token-aware completion distances prepared once per DFA/domain. Each candidate
// token is admitted only if an EOS-terminated completion still fits both limits.
class TableDfaMask {
    friend struct MaskPersistence;
    TableDfaMask() = default;
    friend class ExcludedDfaMask;
    static constexpr size_t absent=std::numeric_limits<size_t>::max()/2;
    struct Edge {size_t token,next,bytes;};
    TableDfa dfa;
    std::vector<std::vector<Edge>> edges;
    std::vector<std::vector<size_t>> distance;
    // Distinct accepted byte suffixes of length <= b. Prepared once for strict
    // exclusion masks; token aliases never multiply these capacities.
    std::vector<std::vector<size_t>> suffix_capacity;
    size_t eos,limit;
public:
    TableDfaMask(const nlohmann::ordered_json& spec,size_t max_bytes,const std::vector<std::string>& vocabulary,size_t eos_id,
                 bool prepare_exclusions=false):
        dfa(spec),edges(dfa.transitions.size()),eos(eos_id),limit(max_bytes) {
        if(eos>=vocabulary.size() || limit>100000000) throw std::invalid_argument("Invalid DFA mask limits");
        distance.assign(edges.size(),std::vector<size_t>(limit+1,absent));
        std::vector<std::set<std::pair<size_t,size_t>>> costs(edges.size());
        // Token spellings share many byte prefixes. Traverse each distinct
        // prefix once per DFA state, pruning paths that cannot reach acceptance.
        // Keep every token ID at a terminal: different tokens may decode alike.
        struct Prefix {
            std::vector<std::pair<unsigned char,size_t>> children;
            std::vector<size_t> tokens;
            size_t length=0;
        };
        std::vector<Prefix> trie(1);
        for(size_t token=0;token<vocabulary.size();++token) {
            const auto& bytes=vocabulary[token];
            if(token==eos || bytes.empty() || bytes.size()>limit) continue;
            size_t node=0;
            for(unsigned char byte:bytes) {
                size_t next=trie.size();
                for(auto [label,target]:trie[node].children) if(label==byte) {next=target;break;}
                if(next==trie.size()) {
                    size_t length=trie[node].length+1;
                    trie[node].children.emplace_back(byte,next);
                    trie.push_back(Prefix{});trie.back().length=length;
                }
                node=next;
            }
            trie[node].tokens.push_back(token);
        }
        for(size_t q=0;q<edges.size();++q) {
            std::vector<std::pair<size_t,size_t>> pending{{0,q}};
            while(!pending.empty()) {
                auto [node,state]=pending.back();pending.pop_back();
                const auto& prefix=trie[node];
                if(!prefix.tokens.empty()) {
                    for(auto token:prefix.tokens) edges[q].push_back({token,state,prefix.length});
                    costs[q].emplace(state,prefix.length);
                }
                for(auto [byte,child]:prefix.children) {
                    int next=dfa.transitions[state][byte];
                    if(next>=0 && dfa.distance[next]>=0) pending.emplace_back(child,static_cast<size_t>(next));
                }
            }
        }
        // Lexicographic shortest paths give (fewest tokens including EOS,
        // least bytes among those paths). Above that byte threshold the exact
        // budgeted distance cannot improve; only smaller budgets need the DP.
        using Cost=std::pair<size_t,size_t>;
        using Work=std::tuple<size_t,size_t,size_t>;
        std::vector<Cost> shortest(edges.size(),{absent,absent});
        std::vector<std::vector<Cost>> reverse(edges.size());
        std::priority_queue<Work,std::vector<Work>,std::greater<Work>> pending;
        for(size_t q=0;q<edges.size();++q) {
            for(auto [next,length]:costs[q]) reverse[next].emplace_back(q,length);
            if(dfa.accepting[q]) {shortest[q]={1,0};pending.emplace(1,0,q);}
        }
        while(!pending.empty()) {
            auto [tokens,bytes,q]=pending.top();pending.pop();
            if(shortest[q]!=Cost{tokens,bytes}) continue;
            for(auto [previous,length]:reverse[q]) {
                Cost candidate{tokens+1,bytes+length};
                if(candidate<shortest[previous]) {
                    shortest[previous]=candidate;
                    pending.emplace(candidate.first,candidate.second,previous);
                }
            }
        }
        size_t frontier=0;
        for(size_t q=0;q<edges.size();++q) {
            auto [tokens,bytes]=shortest[q];
            if(tokens==absent) continue;
            if(bytes<=limit) std::fill(distance[q].begin()+bytes,distance[q].end(),tokens);
            frontier=std::max(frontier,std::min(bytes,limit+1));
        }
        for(size_t bytes=0;bytes<frontier;++bytes) for(size_t q=0;q<edges.size();++q) {
            if(shortest[q].first==absent || bytes>=shortest[q].second) continue;
            for(auto [next,length]:costs[q]) if(length<=bytes) distance[q][bytes]=std::min(distance[q][bytes],1+distance[next][bytes-length]);
        }
        if(prepare_exclusions) {
            std::array<bool,256> fallback{};
            for(size_t token=0;token<vocabulary.size();++token)
                if(token!=eos && vocabulary[token].size()==1)
                    fallback[static_cast<unsigned char>(vocabulary[token][0])]=true;
            if(!std::all_of(fallback.begin(),fallback.end(),[](bool v){return v;}))
                throw std::invalid_argument("AOT_EXCLUSIONS_REQUIRE_BYTE_FALLBACK");
            suffix_capacity.assign(edges.size(),std::vector<size_t>(limit+1));
            for(size_t bytes=0;bytes<=limit;++bytes) for(size_t q=0;q<edges.size();++q) {
                size_t count=dfa.accepting[q]?1:0;
                if(bytes) for(int next:dfa.transitions[q]) if(next>=0) {
                    const auto additional=suffix_capacity[static_cast<size_t>(next)][bytes-1];
                    count=additional>std::numeric_limits<size_t>::max()-count
                        ?std::numeric_limits<size_t>::max():count+additional;
                }
                suffix_capacity[q][bytes]=count;
            }
        }
    }
    bool aot_exclusions_prepared() const {return !suffix_capacity.empty();}
    size_t initial_state(size_t bytes) const {
        if(bytes>limit) throw std::invalid_argument("Budget exceeds compiled DFA byte table");return limit-bytes;
    }
    std::vector<size_t> allowed(size_t state,size_t tokens) const {
        size_t q=state/(limit+1),used=state%(limit+1);
        if(q>=edges.size()) throw std::invalid_argument("Invalid DFA mask state");
        std::vector<size_t> out;if(!tokens) return out;
        if(dfa.accepting[q]) out.push_back(eos);
        for(const auto& edge:edges[q]) if(edge.bytes<=limit-used && distance[edge.next][limit-used-edge.bytes]<tokens) out.push_back(edge.token);
        std::sort(out.begin(),out.end());return out;
    }
    size_t advance(size_t state,size_t token,size_t tokens) const {
        auto legal=allowed(state,tokens);
        if(!std::binary_search(legal.begin(),legal.end(),token)) throw std::invalid_argument("Masked token");
        if(token==eos) return edges.size()*(limit+1);
        for(const auto& edge:edges[state/(limit+1)]) if(edge.token==token) return edge.next*(limit+1)+state%(limit+1)+edge.bytes;
        throw std::logic_error("Missing DFA token transition");
    }
    bool finished(size_t state) const {return state==edges.size()*(limit+1);}
};
