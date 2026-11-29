#pragma once
#include "mask_session.hpp"

// Versioned data-only snapshots. Loading restores prepared tables directly; it
// never invokes vocabulary traversal, shortest-path construction or token linking.
struct MaskPersistence {
    using J=MaskJson;
    static size_t number(const J& j) {
        if(!j.is_number_integer() || (!j.is_number_unsigned() && j.get<int64_t>()<0))
            throw std::invalid_argument("INVALID_MASK_ARTIFACT: expected unsigned integer");
        return j.get<size_t>();
    }
    static void require(bool ok) {if(!ok) throw std::invalid_argument("INVALID_MASK_ARTIFACT");}
    static void array(const J& j,size_t n) {require(j.is_array() && j.size()==n);}
    static J vocabulary(const MaskVocabulary& v) {
        J bytes=J::array();
        for(const auto& token:v.bytes) {J b=J::array();for(unsigned char c:token)b.push_back(c);bytes.push_back(std::move(b));}
        return J{{"vocabulary",bytes},{"eos_id",v.eos}};
    }
    template<class Rows> static J edges(const Rows& rows) {
        J result=J::array();
        for(const auto& row:rows) {J out=J::array();for(const auto& e:row)out.push_back(J::array({e.token,e.next,e.bytes}));result.push_back(std::move(out));}
        return result;
    }
    template<class Rows> static void load_edges(Rows& rows,const J& input,size_t count,size_t limit,const MaskVocabulary& vocab) {
        array(input,count);
        for(size_t q=0;q<count;++q) {
            require(input[q].is_array());std::set<size_t> seen;
            for(const auto& e:input[q]) {
                array(e,3);size_t t=number(e[0]),n=number(e[1]),b=number(e[2]);
                require(t<vocab.bytes.size() && t!=vocab.eos && n<count && b>0 && b<=limit && b==vocab.bytes[t].size() && seen.insert(t).second);
                rows[q].push_back({t,n,b});
            }
        }
    }
    // Completion rows eventually stabilize. Encode equal runs before building
    // JSON nodes, avoiding one allocated JSON value per repeated table cell.
    // This changes storage only: load restores the exact prepared dense table.
    static J table(const std::vector<std::vector<size_t>>& rows) {
        J out=J::array();
        for(const auto& row:rows) {
            std::vector<std::pair<size_t,size_t>> runs;
            for(auto value:row) {
                if(!runs.empty() && runs.back().second==value) ++runs.back().first;
                else runs.emplace_back(1,value);
            }
            if(runs.size()<row.size()/2) {
                J encoded=J::array();
                for(auto [count,value]:runs) encoded.push_back(J::array({count,value}));
                out.push_back(J{{"runs",std::move(encoded)}});
            } else out.push_back(row);
        }
        return out;
    }
    static std::vector<std::vector<size_t>> table(const J& j,size_t n,size_t width,bool capacity=false) {
        array(j,n);std::vector<std::vector<size_t>> out;
        for(const auto& row:j) {
            out.emplace_back();auto& target=out.back();target.reserve(width);
            auto valid=[&](size_t value){require(capacity || value<=std::numeric_limits<size_t>::max()/2);};
            if(row.is_object()) {
                require(row.size()==1 && row.contains("runs") && row["runs"].is_array());
                for(const auto& run:row["runs"]) {
                    array(run,2);auto count=number(run[0]),value=number(run[1]);valid(value);
                    require(count>0 && count<=width-target.size());
                    target.insert(target.end(),count,value);
                }
                require(target.size()==width);
            } else {
                array(row,width);
                for(const auto& raw:row){auto value=number(raw);valid(value);target.push_back(value);}
            }
        }
        return out;
    }
    template<class M> static J trie(const M& m) {
        J rows=J::array();for(const auto& n:m.nodes)rows.push_back(J{{"terminal",n.terminal},{"distance",n.distance},{"tokens",n.tokens}});
        return J{{"nodes",rows}};
    }
    template<class M> static void load_trie(M& m,const J& j,const MaskVocabulary& vocab) {
        const auto& rows=j.at("nodes");require(rows.is_array()&&!rows.empty());m.nodes.clear();m.eos=vocab.eos;
        for(size_t q=0;q<rows.size();++q) {
            const auto& row=rows[q];
            if constexpr(std::is_same_v<M,CountMask>)m.nodes.emplace_back(CountMask::Key{0,0,0,false});
            else m.nodes.emplace_back();
            auto& node=m.nodes.back();require(row.at("terminal").is_boolean());node.terminal=row.at("terminal").get<bool>();node.distance=number(row.at("distance"));require(node.distance<=std::numeric_limits<size_t>::max()/2);
            require(row.at("tokens").is_array());std::set<size_t> seen;
            for(const auto& edge:row.at("tokens")) {array(edge,2);size_t t=number(edge[0]),n=number(edge[1]);require(t<vocab.bytes.size()&&t!=vocab.eos&&!vocab.bytes[t].empty()&&n>q&&n<rows.size()&&seen.insert(t).second);node.tokens.emplace_back(t,n);}
        }
        // Verify stored DAG completion distances without rebuilding token edges.
        for(size_t q=m.nodes.size();q-->0;) {
            size_t expected=m.nodes[q].terminal?1:std::numeric_limits<size_t>::max()/2;
            for(auto [t,n]:m.nodes[q].tokens){(void)t;expected=std::min(expected,1+m.nodes[n].distance);}
            require(m.nodes[q].distance==expected);
        }
    }
    static J save(const FiniteMask& m){return trie(m);}
    static J save(const CountMask& m){return trie(m);}
    template<class D> static J save(const ByteDfaMask<D>& m) {
        J result=J::object();result.get_ref<J::object_t&>().reserve(3);
        result["limit"]=m.limit;result["edges"]=edges(m.edges);result["distance"]=table(m.distance);
        return result;
    }
    static J save(const TableDfaMask& m) {
        J result=J::object();result.get_ref<J::object_t&>().reserve(5);
        result["limit"]=m.limit;result["edges"]=edges(m.edges);result["distance"]=table(m.distance);
        result["suffix_capacity"]=table(m.suffix_capacity);
        J dfa=J::object();dfa.get_ref<J::object_t&>().reserve(3);
        dfa["transitions"]=m.dfa.transitions;dfa["accepting"]=m.dfa.accepting;dfa["distance"]=m.dfa.distance;
        result["dfa"]=std::move(dfa);return result;
    }
    static J save(const BoundedStringMask& m) {
        J ed=J::array(),cost=J::array();
        for(const auto& row:m.edges){J a=J::array();for(auto e:row)a.push_back(J::array({e.token,e.next,e.bytes,e.chars}));ed.push_back(a);}
        for(const auto& row:m.completion){J a=J::array();for(auto c:row)a.push_back(J::array({c.bytes,c.chars,c.tokens}));cost.push_back(a);}
        return J{{"limit",m.limit},{"maximum",m.maximum},{"edges",ed},{"completion",cost}};
    }
    static size_t limit(const J& j) {auto n=number(j.at("limit"));require(n<=100000000);return n;}
    template<class M> static M load(const J& j,const MaskVocabulary& v) {
        M m;
        if constexpr(std::is_same_v<M,FiniteMask> || std::is_same_v<M,CountMask>) load_trie(m,j,v);
        else if constexpr(std::is_same_v<M,TableDfaMask>) {
            m.eos=v.eos;m.limit=limit(j);const auto& d=j.at("dfa");const auto& tr=d.at("transitions");require(tr.is_array()&&!tr.empty());
            size_t n=tr.size();require(n<=SIZE_MAX/(m.limit+1));
            array(d.at("accepting"),n);array(d.at("distance"),n);
            for(size_t q=0;q<n;++q) {
                array(tr[q],256);std::array<int,256> row;
                for(size_t b=0;b<256;++b){require(tr[q][b].is_number_integer());auto x=tr[q][b].get<int64_t>();require(x>=-1 && x<static_cast<int64_t>(n));row[b]=static_cast<int>(x);}
                m.dfa.transitions.push_back(row);require(d.at("accepting")[q].is_boolean());m.dfa.accepting.push_back(d.at("accepting")[q].get<bool>());
                auto dist=d.at("distance")[q];require(dist.is_number_integer());auto x=dist.get<int64_t>();require(x>=-1&&x<static_cast<int64_t>(n));m.dfa.distance.push_back(static_cast<int>(x));
            }
            m.edges.resize(n);load_edges(m.edges,j.at("edges"),n,m.limit,v);m.distance=table(j.at("distance"),n,m.limit+1);
            require(j.at("suffix_capacity").is_array());if(!j.at("suffix_capacity").empty())m.suffix_capacity=table(j.at("suffix_capacity"),n,m.limit+1,true);
        } else if constexpr(std::is_same_v<M,BoundedStringMask>) {
            m.eos=v.eos;m.limit=limit(j);m.maximum=number(j.at("maximum"));require(m.limit>=2&&m.maximum<=m.limit&&m.maximum<SIZE_MAX/StringDfa::states/(m.limit+1));
            array(j.at("edges"),StringDfa::states);array(j.at("completion"),StringDfa::states);
            for(size_t q=0;q<StringDfa::states;++q) {
                require(j.at("edges")[q].is_array());std::set<size_t> seen;
                for(const auto& e:j.at("edges")[q]) {array(e,4);auto t=number(e[0]),n=number(e[1]),b=number(e[2]),c=number(e[3]);require(t<v.bytes.size()&&t!=v.eos&&n<StringDfa::states&&b>0&&b<=m.limit&&b==v.bytes[t].size()&&c<=m.maximum&&seen.insert(t).second);m.edges[q].push_back({t,n,b,c});}
                require(j.at("completion")[q].is_array());for(const auto& c:j.at("completion")[q]) {array(c,3);auto b=number(c[0]),ch=number(c[1]),t=number(c[2]);require(b<=m.limit&&ch<=m.maximum&&t>0&&t<=StringDfa::states);m.completion[q].push_back({b,ch,t});}
            }
        } else {
            m.eos=v.eos;m.limit=limit(j);load_edges(m.edges,j.at("edges"),M::states,m.limit,v);m.distance=table(j.at("distance"),M::states,m.limit+1);
        }
        return m;
    }
    static J domain(const MaskDomain& d) {
        static const std::array<const char*,7> names={"finite","count","number","integer","string","dfa","bounded_string"};
        J result=J::object();result.get_ref<J::object_t&>().reserve(3);
        result["type"]=names[d.mask.index()];result["default_bytes"]=d.default_bytes;
        result["prepared"]=std::visit([](const auto& m){return save(m);},d.mask);
        return result;
    }
    static std::shared_ptr<const MaskDomain> domain(const J& j,std::shared_ptr<const MaskVocabulary> v) {
        auto type=j.at("type").get<std::string>();auto bytes=number(j.at("default_bytes"));const auto& p=j.at("prepared");
        auto make=[&](auto mask){return std::make_shared<const MaskDomain>(v,bytes,MaskDomain::Mask(std::move(mask)));};
        if(type=="finite"){require(bytes==0);return make(load<FiniteMask>(p,*v));}
        if(type=="count"){require(bytes==0);return make(load<CountMask>(p,*v));}
        require(bytes==limit(p));
        if(type=="number")return make(load<NumberMask>(p,*v));
        if(type=="integer")return make(load<IntegerMask>(p,*v));
        if(type=="string")return make(load<StringMask>(p,*v));
        if(type=="dfa")return make(load<TableDfaMask>(p,*v));
        if(type=="bounded_string")return make(load<BoundedStringMask>(p,*v));
        throw std::invalid_argument("INVALID_MASK_ARTIFACT: unknown type");
    }
};
