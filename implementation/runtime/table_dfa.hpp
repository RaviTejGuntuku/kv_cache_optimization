#pragma once
#include <nlohmann/json.hpp>
#include <vector>
#include <array>
#include <queue>
#include <string>
#include <stdexcept>
#include <algorithm>

// Compiler-produced byte automaton. All expensive regex operations are absent
// here: execution is table lookup; shortest suffix costs are linear graph work
// when loading the artifact, before any model decision.
struct TableDfa {
private:
    friend struct MaskPersistence;
    friend class TableDfaMask;
    TableDfa() = default;
public:
    std::vector<std::array<int,256>> transitions;
    std::vector<bool> accepting;
    std::vector<int> distance;
    explicit TableDfa(const nlohmann::ordered_json& spec) {
        const auto& rows=spec.at("transitions");
        if(!rows.is_array() || rows.empty()) throw std::invalid_argument("Empty DFA");
        accepting=spec.at("accepting").get<std::vector<bool>>();
        if(accepting.size()!=rows.size()) throw std::invalid_argument("Invalid DFA terminals");
        for(const auto& row:rows) {
            if(!row.is_array() || (row.size()!=128 && row.size()!=256)) throw std::invalid_argument("Invalid DFA alphabet");
            std::array<int,256> values; values.fill(-1);
            for(size_t c=0;c<row.size();++c) {
                if(!row[c].is_number_integer()) throw std::invalid_argument("Invalid DFA target");
                auto target=row[c].get<int64_t>();
                if(target< -1 || target>=static_cast<int64_t>(rows.size())) throw std::invalid_argument("Invalid DFA target");
                values[c]=static_cast<int>(target);
            }
            transitions.push_back(values);
        }
        std::vector<std::vector<size_t>> reverse(rows.size());
        for(size_t q=0;q<rows.size();++q) for(int r:transitions[q]) if(r>=0) reverse[r].push_back(q);
        distance.assign(rows.size(),-1);std::queue<size_t> pending;
        for(size_t q=0;q<rows.size();++q) if(accepting[q]) {distance[q]=0;pending.push(q);}
        while(!pending.empty()) {auto q=pending.front();pending.pop();for(auto r:reverse[q]) if(distance[r]<0) {distance[r]=distance[q]+1;pending.push(r);}}
        if(distance[0]<0) throw std::invalid_argument("Empty DFA language");
    }
    bool accepts(const std::string& wire) const {
        int q=0;for(unsigned char c:wire) {q=transitions[q][c];if(q<0) return false;}return accepting[q];
    }
};
