#pragma once
#include <array>
#include <map>
#include <tuple>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>

// Canonical nonnegative integer answers in [lower, upper]. States track length
// and comparison with bound prefixes; no enumeration of the integers is needed.
class CountMask {
    friend struct MaskPersistence;
    CountMask() = default;
    static constexpr size_t absent=std::numeric_limits<size_t>::max()/2;
    using Key=std::tuple<size_t,int,int,bool>;
    struct Node {
        Key key;
        std::array<size_t,10> digits;
        std::vector<std::pair<size_t,size_t>> tokens;
        bool terminal=false;
        size_t distance=absent;
        explicit Node(Key k):key(k) { digits.fill(absent); }
    };
    std::vector<Node> nodes;
    size_t eos;
public:
    CountMask(size_t lower,size_t upper,const std::vector<std::string>& vocabulary,size_t eos_id):eos(eos_id) {
        if(lower>upper || eos>=vocabulary.size()) throw std::invalid_argument("Invalid interval or EOS");
        std::string lo=std::to_string(lower), hi=std::to_string(upper);
        std::map<Key,size_t> ids;
        auto insert=[&](Key key) {
            auto [it,added]=ids.emplace(key,nodes.size());
            if(added) nodes.emplace_back(key);
            return it->second;
        };
        insert({0,0,0,false});
        auto compare=[](int old,size_t length,char digit,const std::string& bound) {
            return old || length>=bound.size()?old:(digit>bound[length]?1:digit<bound[length]?-1:0);
        };
        for(size_t state=0;state<nodes.size();++state) {
            auto [length,cl,ch,zero]=nodes[state].key;
            nodes[state].terminal=length>0 && length>=lo.size() && length<=hi.size()
                && (length!=lo.size() || cl>=0) && (length!=hi.size() || ch<=0);
            if(zero || length==hi.size()) continue;
            for(size_t digit=0;digit<10;++digit) {
                auto next=insert({length+1,compare(cl,length,'0'+digit,lo),
                                  compare(ch,length,'0'+digit,hi),length==0 && digit==0});
                nodes[state].digits[digit]=next;
            }
        }
        for(size_t state=0;state<nodes.size();++state) {
            for(size_t token=0;token<vocabulary.size();++token) {
                if(token==eos || vocabulary[token].empty()) continue;
                size_t next=state;
                for(unsigned char c:vocabulary[token]) {
                    if(c<'0' || c>'9') { next=absent; break; }
                    next=nodes[next].digits[c-'0'];
                    if(next==absent) break;
                }
                if(next!=absent) nodes[state].tokens.emplace_back(token,next);
            }
        }
        // Breadth-first construction orders states by increasing digit length.
        for(size_t state=nodes.size();state-->0;) {
            if(nodes[state].terminal) nodes[state].distance=1;
            for(auto [token,next]:nodes[state].tokens) {
                (void)token;
                nodes[state].distance=std::min(nodes[state].distance,1+nodes[next].distance);
            }
        }
    }
    size_t state_count() const { return nodes.size(); }
    std::vector<size_t> allowed(size_t state,size_t remaining) const {
        const auto& node=nodes.at(state); std::vector<size_t> result;
        if(!remaining) return result;
        if(node.terminal) result.push_back(eos);
        for(auto [token,next]:node.tokens) if(nodes[next].distance<remaining) result.push_back(token);
        std::sort(result.begin(),result.end()); return result;
    }
    size_t advance(size_t state,size_t token,size_t remaining) const {
        auto legal=allowed(state,remaining);
        if(std::find(legal.begin(),legal.end(),token)==legal.end()) throw std::invalid_argument("Masked token");
        if(token==eos) return nodes.size();
        for(auto [id,next]:nodes.at(state).tokens) if(id==token) return next;
        throw std::logic_error("Missing token transition");
    }
    bool finished(size_t state) const { return state==nodes.size(); }
};
