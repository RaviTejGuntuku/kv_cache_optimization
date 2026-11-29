#pragma once
#include "table_dfa_mask.hpp"

// Request-local finite-word exclusion overlay. The immutable base owns all
// vocabulary transitions and completion tables; only excluded-prefix states
// need additional edges and completion costs. No accepted values are enumerated.
class ExcludedDfaMask {
    using Edge=TableDfaMask::Edge;
    struct Prefix {
        std::vector<std::pair<unsigned char,size_t>> children;
        size_t base_state=0;
        bool excluded=false;
        std::vector<size_t> suffix_lengths;
    };
    const TableDfaMask* base;
    std::vector<Prefix> trie{1};
    std::vector<std::vector<Edge>> edges;
    std::vector<std::vector<size_t>> distance;
    size_t base_count,limit,eos;
    const std::vector<std::string>* vocabulary;
    bool prepared;
    size_t base_state(size_t q) const {
        return q<base_count?q:trie[q-base_count].base_state;
    }
    size_t excluded_destination(size_t q,const Edge& edge) const {
        if(q<base_count) return edge.next;
        size_t node=q-base_count;
        for(unsigned char byte:vocabulary->at(edge.token)) {
            size_t child=trie.size();
            for(auto [label,target]:trie[node].children) if(label==byte) {child=target;break;}
            if(child==trie.size()) return edge.next;
            node=child;
        }
        return base_count+node;
    }
    bool available(size_t q,size_t bytes) const {
        const auto capacity=base->suffix_capacity[base_state(q)][bytes];
        if(q<base_count) return capacity!=0;
        const auto& lengths=trie[q-base_count].suffix_lengths;
        const auto blocked=static_cast<size_t>(std::upper_bound(lengths.begin(),lengths.end(),bytes)-lengths.begin());
        return capacity>blocked;
    }
    bool terminal(size_t q) const {
        return q<base_count?base->dfa.accepting[q]:
            base->dfa.accepting[trie[q-base_count].base_state] && !trie[q-base_count].excluded;
    }
    size_t completion(size_t q,size_t bytes) const {
        return q<base_count?base->distance[q][bytes]:distance[q-base_count][bytes];
    }
    const std::vector<Edge>& outgoing(size_t q) const {
        return q<base_count?base->edges[q]:edges[q-base_count];
    }
public:
    ExcludedDfaMask(const TableDfaMask& underlying,const std::vector<std::string>& excluded,
                    const std::vector<std::string>& vocabulary):
        base(&underlying),base_count(base->edges.size()),limit(base->limit),eos(base->eos),
        vocabulary(&vocabulary),prepared(base->aot_exclusions_prepared()) {
        if(excluded.size()==std::numeric_limits<size_t>::max())
            throw std::invalid_argument("Exclusion count exceeds saturated capacity certificate");
        for(const auto& wire:excluded) {
            // A shared blocked-key set may contain literals from another key
            // domain. Subtracting those words cannot change this language.
            if(wire.size()>limit || !base->dfa.accepts(wire)) continue;
            size_t node=0;
            if(prepared) trie[node].suffix_lengths.push_back(wire.size());
            size_t consumed=0;
            for(unsigned char byte:wire) {
                size_t next=trie.size();
                for(auto [label,child]:trie[node].children) if(label==byte) {next=child;break;}
                if(next==trie.size()) {
                    size_t state=static_cast<size_t>(base->dfa.transitions[trie[node].base_state][byte]);
                    trie[node].children.emplace_back(byte,next);
                    trie.push_back(Prefix{});trie.back().base_state=state;
                }
                node=next;
                if(prepared) trie[node].suffix_lengths.push_back(wire.size()-++consumed);
            }
            if(trie[node].excluded) throw std::invalid_argument("Duplicate excluded wire");
            trie[node].excluded=true;
        }
        // Strict mode constructs only excluded-value membership data. All token
        // transitions and language-capacity DP belong to the immutable base.
        if(prepared) {
            for(auto& node:trie) std::sort(node.suffix_lengths.begin(),node.suffix_lengths.end());
            return;
        }
        edges.resize(trie.size());
        std::vector<std::set<std::pair<size_t,size_t>>> costs(trie.size());
        for(size_t q=0;q<trie.size();++q) for(const auto& edge:base->edges[trie[q].base_state]) {
            size_t node=q;bool diverged=false;
            for(unsigned char byte:vocabulary[edge.token]) {
                size_t child=trie.size();
                for(auto [label,target]:trie[node].children) if(label==byte) {child=target;break;}
                if(child==trie.size()) {diverged=true;break;}
                node=child;
            }
            size_t next=diverged?edge.next:base_count+node;
            edges[q].push_back({edge.token,next,edge.bytes});costs[q].emplace(next,edge.bytes);
        }
        distance.assign(trie.size(),std::vector<size_t>(limit+1,TableDfaMask::absent));
        for(size_t bytes=0;bytes<=limit;++bytes) for(size_t q=0;q<trie.size();++q) {
            if(terminal(base_count+q)) distance[q][bytes]=1;
            for(auto [next,length]:costs[q]) if(length<=bytes)
                distance[q][bytes]=std::min(distance[q][bytes],1+completion(next,bytes-length));
        }
    }
    size_t initial_state(size_t bytes) const {
        if(bytes>limit) throw std::invalid_argument("Budget exceeds excluded DFA table");
        return base_count*(limit+1)+limit-bytes;
    }
    std::vector<size_t> allowed(size_t state,size_t tokens) const {
        size_t q=state/(limit+1),used=state%(limit+1);
        if(q>=base_count+trie.size()) throw std::invalid_argument("Invalid exclusion mask state");
        std::vector<size_t> result;if(!tokens) return result;
        if(prepared) {
            const auto bytes=limit-used;
            if(tokens<=bytes) throw std::invalid_argument("AOT_EXCLUSION_TOKEN_BUDGET_TOO_SMALL");
            if(terminal(q)) result.push_back(eos);
            for(const auto& edge:base->edges[base_state(q)])
                if(edge.bytes<=bytes && available(excluded_destination(q,edge),bytes-edge.bytes))
                    result.push_back(edge.token);
            std::sort(result.begin(),result.end());return result;
        }
        if(terminal(q)) result.push_back(eos);
        for(const auto& edge:outgoing(q))
            if(edge.bytes<=limit-used && completion(edge.next,limit-used-edge.bytes)<tokens) result.push_back(edge.token);
        std::sort(result.begin(),result.end());return result;
    }
    size_t advance(size_t state,size_t token,size_t tokens) const {
        auto legal=allowed(state,tokens);
        if(!std::binary_search(legal.begin(),legal.end(),token)) throw std::invalid_argument("Masked token");
        if(token==eos) return (base_count+trie.size())*(limit+1);
        if(prepared) {
            const auto q=state/(limit+1);
            for(const auto& edge:base->edges[base_state(q)]) if(edge.token==token)
                return excluded_destination(q,edge)*(limit+1)+state%(limit+1)+edge.bytes;
            throw std::logic_error("Missing prepared exclusion token transition");
        }
        for(const auto& edge:outgoing(state/(limit+1)))
            if(edge.token==token) return edge.next*(limit+1)+state%(limit+1)+edge.bytes;
        throw std::logic_error("Missing excluded DFA token transition");
    }
    bool finished(size_t state) const {return state==(base_count+trie.size())*(limit+1);}
};
