#pragma once
#include "string_mask.hpp"
#include <array>
#include <tuple>

// Upper-bound-only strings: retain the 16 lexical states, not their product
// with every possible character count. Completion costs form Pareto frontiers.
// Removing a repeated lexical state from a completion cannot increase bytes,
// characters or tokens, so every nondominated completion has a simple path.
class BoundedStringMask {
    friend struct MaskPersistence;
    BoundedStringMask() = default;
    struct Cost { size_t bytes,chars,tokens; };
    struct Edge { size_t token,next,bytes,chars; };
    std::array<std::vector<Edge>,StringDfa::states> edges;
    std::array<std::vector<Cost>,StringDfa::states> completion;
    size_t eos,limit,maximum;
    static bool dominates(const Cost& a,const Cost& b) {
        return a.bytes<=b.bytes && a.chars<=b.chars && a.tokens<=b.tokens;
    }
    static void insert(std::vector<Cost>& costs,Cost value) {
        for(const auto& cost:costs) if(dominates(cost,value)) return;
        costs.erase(std::remove_if(costs.begin(),costs.end(),[&](const auto& cost){return dominates(value,cost);}),costs.end());
        costs.push_back(value);
    }
    size_t encode(size_t lexical,size_t chars,size_t used) const {
        return (chars*StringDfa::states+lexical)*(limit+1)+used;
    }
public:
    BoundedStringMask(size_t max_chars,size_t max_bytes,const std::vector<std::string>& vocabulary,size_t eos_id):
        eos(eos_id),limit(max_bytes),maximum(std::min(max_chars,max_bytes)) {
        if(eos>=vocabulary.size() || limit>100000000 || limit<2)
            throw std::invalid_argument("Invalid bounded string limits");
        std::array<std::array<std::vector<Cost>,StringDfa::states>,StringDfa::states> costs;
        for(size_t q=0;q<StringDfa::states;++q) for(size_t token=0;token<vocabulary.size();++token) {
            const auto& wire=vocabulary[token];
            if(token==eos || wire.empty() || wire.size()>limit) continue;
            size_t next=q,chars=0;
            for(unsigned char byte:wire) {
                size_t previous=next;next=StringDfa::step(next,byte);
                if(next==StringDfa::absent) break;
                if(next==1 && previous!=0) ++chars;
            }
            if(next==StringDfa::absent || chars>maximum) continue;
            edges[q].push_back({token,next,wire.size(),chars});
            insert(costs[q][next],{wire.size(),chars,1});
        }
        completion[2].push_back({0,0,1}); // EOS consumes a token.
        for(size_t depth=1;depth<StringDfa::states;++depth) {
            auto following=completion;
            for(size_t q=0;q<StringDfa::states;++q) for(size_t next=0;next<StringDfa::states;++next)
                for(const auto& edge:costs[q][next]) for(const auto& suffix:completion[next]) {
                    Cost total{edge.bytes+suffix.bytes,edge.chars+suffix.chars,1+suffix.tokens};
                    if(total.bytes<=limit && total.chars<=maximum) insert(following[q],total);
                }
            completion=std::move(following);
        }
    }
    size_t initial_state(size_t bytes) const {
        if(bytes>limit) throw std::invalid_argument("Budget exceeds bounded string domain");
        return encode(0,0,limit-bytes);
    }
    std::vector<size_t> allowed(size_t state,size_t tokens) const {
        size_t used=state%(limit+1),q=(state/(limit+1))%StringDfa::states,chars=state/(limit+1)/StringDfa::states;
        if(chars>maximum) throw std::invalid_argument("Invalid bounded string state");
        std::vector<size_t> out;if(!tokens) return out;
        if(StringDfa::terminal(q)) out.push_back(eos);
        for(const auto& edge:edges[q]) {
            if(edge.bytes>limit-used || edge.chars>maximum-chars) continue;
            for(const auto& cost:completion[edge.next])
                if(cost.bytes<=limit-used-edge.bytes && cost.chars<=maximum-chars-edge.chars && cost.tokens<tokens) {
                    out.push_back(edge.token);break;
                }
        }
        std::sort(out.begin(),out.end());return out;
    }
    size_t advance(size_t state,size_t token,size_t tokens) const {
        auto legal=allowed(state,tokens);
        if(!std::binary_search(legal.begin(),legal.end(),token)) throw std::invalid_argument("Masked token");
        if(token==eos) return SIZE_MAX;
        size_t used=state%(limit+1),q=(state/(limit+1))%StringDfa::states,chars=state/(limit+1)/StringDfa::states;
        for(const auto& edge:edges[q]) if(edge.token==token) return encode(edge.next,chars+edge.chars,used+edge.bytes);
        throw std::logic_error("Missing bounded string edge");
    }
    bool finished(size_t state) const {return state==SIZE_MAX;}
};
