#pragma once
#include <map>
#include <string>
#include <vector>
#include <limits>
#include <stdexcept>
#include <algorithm>

// Exact finite wire-language automaton. Token strings are decoded bytes, not
// vocabulary display strings. Empty/special tokens are disabled except EOS.
class FiniteMask {
    friend struct MaskPersistence;
    FiniteMask() = default;
    struct Node {
        std::map<unsigned char,size_t> children;
        bool terminal=false;
        std::vector<std::pair<size_t,size_t>> tokens;
        size_t distance=unreachable;
    };
    static constexpr size_t unreachable=std::numeric_limits<size_t>::max()/2;
    std::vector<Node> nodes{1};
    size_t eos;
public:
    FiniteMask(const std::vector<std::string>& values,
               const std::vector<std::string>& vocabulary, size_t eos_id): eos(eos_id) {
        if(values.empty() || eos>=vocabulary.size()) throw std::invalid_argument("Empty language or invalid EOS");
        for(const auto& value:values) {
            size_t state=0;
            for(unsigned char c:value) {
                auto it=nodes[state].children.find(c);
                if(it==nodes[state].children.end()) {
                    size_t child=nodes.size();
                    nodes[state].children[c]=child;
                    nodes.emplace_back(); state=child;
                } else state=it->second;
            }
            nodes[state].terminal=true;
        }
        for(size_t state=0;state<nodes.size();++state) {
            for(size_t token=0;token<vocabulary.size();++token) {
                if(token==eos || vocabulary[token].empty()) continue;
                size_t next=state; bool valid=true;
                for(unsigned char c:vocabulary[token]) {
                    auto it=nodes[next].children.find(c);
                    if(it==nodes[next].children.end()) { valid=false; break; }
                    next=it->second;
                }
                if(valid) nodes[state].tokens.emplace_back(token,next);
            }
        }
        // Every nonempty token advances down the trie. Reverse node order is a
        // topological order even when an inserted value shares an existing prefix.
        for(size_t state=nodes.size();state-->0;) {
            auto& node=nodes[state];
            if(node.terminal) node.distance=1; // Reserve the native EOS token too.
            for(auto [token,next]:node.tokens) {
                (void)token;
                node.distance=std::min(node.distance,1+nodes[next].distance);
            }
        }
    }
    std::vector<size_t> allowed(size_t state,size_t remaining) const {
        const auto& node=nodes.at(state); std::vector<size_t> result;
        if(!remaining) return result;
        if(node.terminal) result.push_back(eos);
        for(auto [token,next]:node.tokens)
            if(nodes[next].distance<remaining) result.push_back(token);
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
