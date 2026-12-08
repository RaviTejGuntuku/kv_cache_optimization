#pragma once
#include "stream_frontier.hpp"
#include "raw_json.hpp"

// A view of one scalar hole into a globally feasible constructor frontier.
// Structure is emitted by the caller. Tokens may not cross a scalar boundary.
class RecordScalar {
    std::string wire;
    bool quoted=false,escaped=false,closed=false;
public:
    std::vector<unsigned char> bytes() const {return {wire.begin(),wire.end()};}
    bool push(unsigned char c) {
        if(closed) return false;
        if(wire.empty()) {
            if(c=='"') quoted=true;
            else if(!(c=='-' || (c>='0' && c<='9') || c=='t' || c=='f' || c=='n')) return false;
        } else if(quoted) {
            if(escaped) escaped=false;
            else if(c=='\\') escaped=true;
            else if(c=='"') {quoted=false;closed=true;}
        } else if(c=='{' || c=='}' || c=='[' || c==']' || c==',' || c==':' || c=='"' || c==' ' || c=='\n' || c=='\r' || c=='\t') return false;
        wire+=static_cast<char>(c);return true;
    }
    bool complete(const StreamFrontier& frontier) const {
        if(wire.empty() || quoted) return false;
        try {parse_raw_json(wire);}
        catch(const std::exception&) {return false;}
        return frontier.complete() || frontier.accepts({','}) || frontier.accepts({'}'}) || frontier.accepts({']'});
    }
    bool accept(StreamFrontier& frontier,const std::vector<unsigned char>& bytes) {
        if(bytes.empty()) return false;
        auto next=*this;auto f=frontier;
        for(auto c:bytes) if(!next.push(c) || !f.accept({c})) return false;
        *this=std::move(next);return frontier.accept(bytes);
    }
    std::vector<bool> mask(const StreamFrontier& frontier,const StreamVocabulary& vocab) const {
        std::vector<bool> allowed(vocab.size,false);
        std::function<void(size_t,const StreamFrontier&,const RecordScalar&)> visit;
        visit=[&](size_t node,const StreamFrontier& f,const RecordScalar& scalar) {
            for(auto token:vocab.nodes[node].tokens) allowed[token]=true;
            for(auto [byte,child]:vocab.nodes[node].children) {
                auto nf=f;auto ns=scalar;
                if(ns.accept(nf,{byte})) visit(child,nf,ns);
            }
        };
        visit(0,frontier,*this);return allowed;
    }
};
