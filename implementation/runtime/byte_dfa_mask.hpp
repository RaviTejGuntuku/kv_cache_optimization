#pragma once
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <limits>

// AOT token/byte completion table for a finite byte DFA. Canonical wire bytes
// equal serialized value bytes for the domains that use this implementation.
template<class Dfa>
class ByteDfaMask {
    friend struct MaskPersistence;
    ByteDfaMask() = default;
    static constexpr size_t states=Dfa::states, absent=std::numeric_limits<size_t>::max()/2;
    struct Edge { size_t token,next,bytes; };
    std::vector<std::vector<Edge>> edges{states};
    std::vector<std::vector<size_t>> distance;
    size_t eos,limit;

public:
    ByteDfaMask(size_t max_bytes,const std::vector<std::string>& vocabulary,size_t eos_id):eos(eos_id),limit(max_bytes) {
        if(eos>=vocabulary.size() || limit>100000000) throw std::invalid_argument("Invalid EOS or byte limit");
        distance.assign(states,std::vector<size_t>(limit+1,absent));
        std::vector<std::map<std::pair<size_t,size_t>,bool>> costs(states);
        for(size_t s=0;s<states;++s) {
            for(size_t token=0;token<vocabulary.size();++token) {
                const auto& bytes=vocabulary[token];
                if(token==eos || bytes.empty() || bytes.size()>limit) continue;
                size_t next=s;
                for(unsigned char c:bytes) { next=Dfa::step(next,c); if(next==absent) break; }
                if(next!=absent) {
                    edges[s].push_back({token,next,bytes.size()});
                    costs[s][{next,bytes.size()}]=true;
                }
            }
        }
        // Byte consumption strictly decreases along every dependency; cycles in
        // the lexical DFA do not require a runtime search or fixed-point solver.
        for(size_t bytes=0;bytes<=limit;++bytes) {
            for(size_t s=0;s<states;++s) {
                if(Dfa::terminal(s)) distance[s][bytes]=1; // EOS consumes one token.
                for(const auto& [cost,unused]:costs[s]) {
                    (void)unused;
                    auto [next,length]=cost;
                    if(length<=bytes) distance[s][bytes]=std::min(distance[s][bytes],1+distance[next][bytes-length]);
                }
            }
        }
    }
    size_t initial_state(size_t available_bytes) const {
        if(available_bytes>limit) throw std::invalid_argument("Budget exceeds compiled byte table");
        return limit-available_bytes;
    }
    std::vector<size_t> allowed(size_t encoded,size_t remaining_tokens) const {
        size_t s=encoded/(limit+1),used=encoded%(limit+1);
        if(s>=states) throw std::invalid_argument("Invalid mask state");
        std::vector<size_t> result;
        if(!remaining_tokens) return result;
        if(Dfa::terminal(s)) result.push_back(eos);
        for(const auto& edge:edges[s])
            if(edge.bytes<=limit-used && distance[edge.next][limit-used-edge.bytes]<remaining_tokens)
                result.push_back(edge.token);
        std::sort(result.begin(),result.end()); return result;
    }
    size_t advance(size_t encoded,size_t token,size_t remaining_tokens) const {
        auto legal=allowed(encoded,remaining_tokens);
        if(std::find(legal.begin(),legal.end(),token)==legal.end()) throw std::invalid_argument("Masked token");
        if(token==eos) return states*(limit+1);
        size_t s=encoded/(limit+1),used=encoded%(limit+1);
        for(const auto& edge:edges[s]) if(edge.token==token) return edge.next*(limit+1)+used+edge.bytes;
        throw std::logic_error("Missing numeric token transition");
    }
    bool finished(size_t encoded) const { return encoded==states*(limit+1); }
};
