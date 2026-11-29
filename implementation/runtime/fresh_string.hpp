#pragma once
#include "string_mask.hpp"
#include "table_dfa.hpp"
#include <optional>
#include <map>
#include <queue>
#include <set>

// Strict execution consumes AOT distinct-word counts. Only membership and
// length accounting depend on generated keys; no product search is performed.
inline std::optional<size_t> prepared_fresh_minimum(const nlohmann::ordered_json& counts,
        const TableDfa& dfa,const std::vector<std::string>& excluded) {
    std::vector<size_t> taken(counts.size());
    std::set<std::string> distinct(excluded.begin(),excluded.end());
    for(const auto& wire:distinct)
        if(wire.size()<taken.size() && dfa.accepts(wire)) ++taken[wire.size()];
    for(size_t size=0;size<counts.size();++size)
        if(counts.at(size).get<size_t>()>taken[size]) return size;
    return std::nullopt;
}

// Shortest canonical string outside a finite set. The search visits the product
// of a fixed codec DFA and the exclusion trie, never enumerating string values.
template<typename Step, typename Terminal>
std::optional<size_t> fresh_word_minimum(const std::vector<std::string>& excluded,Step step,Terminal terminal) {
    struct Node { std::map<unsigned char,size_t> next; bool terminal=false; };
    std::vector<Node> trie(1);
    for(const auto& wire:excluded) {
        size_t node=0;
        for(unsigned char c:wire) {
            auto it=trie[node].next.find(c);
            if(it==trie[node].next.end()) {
                size_t following=trie.size();trie[node].next[c]=following;
                trie.emplace_back();node=following;
            } else node=it->second;
        }
        trie[node].terminal=true;
    }
    const size_t diverged=trie.size();
    using State=std::pair<size_t,size_t>;
    std::queue<std::pair<State,size_t>> pending;
    std::set<State> seen;
    pending.push({{0,0},0});seen.insert({0,0});
    while(!pending.empty()) {
        auto [state,length]=pending.front();pending.pop();
        auto [codec,node]=state;
        if(terminal(codec) && (node==diverged || !trie[node].terminal)) return length;
        for(size_t c=0;c<256;++c) {
            size_t next=step(codec,static_cast<unsigned char>(c));
            if(next==StringDfa::absent) continue;
            size_t child=diverged;
            if(node!=diverged) {
                auto it=trie[node].next.find(static_cast<unsigned char>(c));
                if(it!=trie[node].next.end()) child=it->second;
            }
            State following={next,child};
            if(seen.insert(following).second) pending.push({following,length+1});
        }
    }
    return std::nullopt;
}

inline size_t fresh_string_minimum(const std::vector<std::string>& excluded) {
    auto result=fresh_word_minimum(excluded,StringDfa::step,StringDfa::terminal);
    if(!result) throw std::logic_error("Finite exclusions cannot exhaust Unicode strings");
    return *result;
}

inline std::optional<size_t> fresh_language_minimum(const TableDfa& dfa,const std::vector<std::string>& excluded) {
    return fresh_word_minimum(excluded,[&](size_t state,unsigned char byte) {
        int next=dfa.transitions[state][byte];
        return next<0?StringDfa::absent:static_cast<size_t>(next);
    },[&](size_t state){return dfa.accepting[state];});
}
