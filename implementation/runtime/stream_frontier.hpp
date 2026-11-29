#pragma once
#include <deque>
#include <map>
#include <set>
#include <variant>
#include <memory>
#include "table_dfa.hpp"
#include "string_length_dfa.hpp"
#include "number_mask.hpp"

struct StreamUnsupported : std::invalid_argument {
    explicit StreamUnsupported(const std::string& operation):std::invalid_argument(operation) {}
};

// An opt-in byte frontier over constructor continuations. Epsilon alternatives
// stay live until actual document bytes distinguish them; no model-facing index
// decisions or replay of prior execution is involved.
class StreamFrontier {
    using Json=nlohmann::ordered_json;
    struct Plan { const Json* node; bool fragment=false; size_t scope=0; };
    struct Emit { std::string bytes; size_t offset=0; };
    struct Domain { size_t id,state=0,used=0,maximum=0; };
    struct Array { const Json* node; size_t index=0; };
    struct Object {
        const Json* node; size_t index=0,scope=0;
        std::vector<bool> required,omitted;
    };
    struct PopObject {};
    struct Limit { size_t start,maximum; };
    using Frame=std::variant<Plan,Emit,Domain,Array,Object,PopObject,Limit>;
    struct State { std::vector<Frame> stack; std::vector<bool> objects; };
    const Json& artifact;
    size_t maximum;
    std::string output;
    std::vector<State> live;
    struct Program {
        std::vector<TableDfa> domains;
        std::map<const Json*,size_t> domain_ids;
        std::map<const Json*,std::string> node_ids;
        Json domain_specs=Json::array();
    };
    std::shared_ptr<Program> program=std::make_shared<Program>();
    static size_t add(size_t a,size_t b) {
        return a>SIZE_MAX-b?SIZE_MAX:a+b;
    }
    static std::string op(const Json& p) { return p.at("op").get<std::string>(); }
    static size_t min(const Json& p) { return p.at("min_bytes").get<size_t>(); }
    static bool terminal(const State& s) { return s.stack.empty(); }
    static void push(State& s,std::string text) {
        if(!text.empty()) s.stack.push_back(Emit{std::move(text)});
    }
    static size_t item_min(const Json& p,size_t index) {
        if(op(p)=="tuple") {
            const auto& prefix=p.at("prefix");
            return min(index<prefix.size()?prefix[index]:p.at("tail"));
        }
        return min(p.at("item"));
    }
    static const Json& item(const Json& p,size_t index) {
        if(op(p)=="tuple") return index<p.at("prefix").size()?p.at("prefix")[index]:p.at("tail");
        return p.at("item");
    }
    size_t frame_min(const Frame& f,const State& s) const {
        return std::visit([&](const auto& frame)->size_t {
            using T=std::decay_t<decltype(frame)>;
            if constexpr(std::is_same_v<T,Emit>) return frame.bytes.size()-frame.offset;
            else if constexpr(std::is_same_v<T,Domain>) {
                int d=program->domains.at(frame.id).distance.at(frame.state);
                return d<0?SIZE_MAX:static_cast<size_t>(d);
            } else if constexpr(std::is_same_v<T,Plan>) {
                size_t n=min(*frame.node);
                return frame.fragment?(n>2?n-2+(s.objects.at(frame.scope)?1:0):0):n;
            } else if constexpr(std::is_same_v<T,Array>) {
                size_t total=1; // closing bracket
                size_t needed=frame.node->at("min_items").template get<size_t>();
                for(size_t i=frame.index;i<needed;++i) total=add(total,item_min(*frame.node,i)+(i?1:0));
                return total;
            } else if constexpr(std::is_same_v<T,Object>) {
                size_t total=0;bool comma=s.objects.at(frame.scope);
                const auto& slots=frame.node->at("slots");
                for(size_t i=frame.index;i<slots.size();++i) if(frame.required[i]) {
                    total=add(total,slots[i].at("name").dump().size()+1+(comma?1:0));
                    total=add(total,min(slots[i].at("plan")));comma=true;
                }
                return total;
            } else return 0;
        },f);
    }
    bool feasible(const State& s) const {
        size_t need=0;
        for(auto it=s.stack.rbegin();it!=s.stack.rend();++it) {
            if(const auto* limit=std::get_if<Limit>(&*it)) {
                size_t used=output.size()-limit->start;
                if(used>limit->maximum || need>limit->maximum-used) return false;
            } else if(const auto* domain=std::get_if<Domain>(&*it)) {
                size_t left=frame_min(*it,s);
                if(domain->used>domain->maximum || left>domain->maximum-domain->used) return false;
                need=add(need,left);
            } else need=add(need,frame_min(*it,s));
        }
        return output.size()<=maximum && need<=maximum-output.size();
    }
    void preload(const Json& node,const std::string& path) {
        if(node.is_object() && node.contains("op") && node.contains("min_bytes")) {
            program->node_ids[&node]=path;
            std::string kind=op(node);
            if(kind=="number_dfa" || kind=="string_dfa" || kind=="string" || kind=="number") {
                Json spec;
                if(kind=="string") spec=string_length_dfa(node.at("min_chars").get<size_t>(),
                    node.at("max_chars").is_null()?SIZE_MAX:node.at("max_chars").get<size_t>(),maximum);
                else if(kind=="number") {
                    if(node.at("integer").get<bool>())
                        throw StreamUnsupported("legacy integer constructor");
                    spec={{"transitions",Json::array()},{"accepting",Json::array()}};
                    for(size_t q=0;q<NumberDfa::states;++q) {
                        std::vector<int> row(256,-1);
                        for(size_t c=0;c<256;++c) {
                            size_t next=NumberDfa::step(q,static_cast<unsigned char>(c));
                            if(next!=NumberDfa::absent) row[c]=static_cast<int>(next);
                        }
                        spec["transitions"].push_back(row);spec["accepting"].push_back(NumberDfa::terminal(q));
                    }
                } else spec=node;
                size_t id=program->domains.size();program->domain_ids[&node]=id;program->domains.emplace_back(spec);
                program->domain_specs.push_back(Json{{"id",id},{"node",path},{"transitions",spec.at("transitions")},{"accepting",spec.at("accepting")}});
            } else if(kind!="finite" && kind!="literal_choices" && kind!="object" && kind!="array" && kind!="tuple"
                    && kind!="call" && kind!="union" && kind!="dispatch" && kind!="object_merge")
                throw StreamUnsupported(kind);
            if(kind=="object" && node.at("open").get<bool>())
                throw StreamUnsupported("open object");
        }
        if(node.is_array()) {
            for(size_t i=0;i<node.size();++i) preload(node[i],path+"/"+std::to_string(i));
            return;
        }
        if(!node.is_object() || !node.contains("op")) return;
        auto kind=op(node);
        if(kind=="object") {
            const auto& slots=node.at("slots");
            for(size_t i=0;i<slots.size();++i) preload(slots[i].at("plan"),path+"/slots/"+std::to_string(i)+"/plan");
        } else if(kind=="union" || kind=="dispatch" || kind=="object_merge") {
            const std::string field=kind=="object_merge"?"parts":"branches";
            const auto& children=node.at(field);
            for(size_t i=0;i<children.size();++i) preload(children[i].at("plan"),path+"/"+field+"/"+std::to_string(i)+"/plan");
        } else if(kind=="array") {
            if(!node.at("item").is_null()) preload(node.at("item"),path+"/item");
        } else if(kind=="tuple") {
            preload(node.at("prefix"),path+"/prefix");
            if(!node.at("tail").is_null()) preload(node.at("tail"),path+"/tail");
        }
    }
    std::string key(const State& s) const {
        std::string out;
        for(bool b:s.objects) out+=b?'1':'0';out+='|';
        for(const auto& f:s.stack) std::visit([&](const auto& frame) {
            using T=std::decay_t<decltype(frame)>;
            out+=std::to_string(f.index())+":";
            if constexpr(std::is_same_v<T,Emit>) out+=Json(frame.bytes).dump()+":"+std::to_string(frame.offset);
            else if constexpr(std::is_same_v<T,Domain>) out+=std::to_string(frame.id)+":"+std::to_string(frame.state)+":"+std::to_string(frame.used)+":"+std::to_string(frame.maximum);
            else if constexpr(std::is_same_v<T,Plan>) out+=program->node_ids.at(frame.node)+(frame.fragment?":f":":v")+":"+std::to_string(frame.scope);
            else if constexpr(std::is_same_v<T,Array>) out+=program->node_ids.at(frame.node)+":"+std::to_string(frame.index);
            else if constexpr(std::is_same_v<T,Object>) {
                out+=program->node_ids.at(frame.node)+":"+std::to_string(frame.index)+":"+std::to_string(frame.scope)+":";
                for(bool b:frame.required) out+=b?'1':'0';out+=':';
                for(bool b:frame.omitted) out+=b?'1':'0';
            } else if constexpr(std::is_same_v<T,Limit>) out+=std::to_string(frame.start)+":"+std::to_string(frame.maximum);
            out+=';';
        },f);
        return out;
    }
    void normalize() {
        std::deque<State> pending(live.begin(),live.end());live.clear();std::set<std::string> visited;
        while(!pending.empty()) {
            State s=std::move(pending.front());pending.pop_front();
            if(!feasible(s) || !visited.insert(key(s)).second) continue;
            if(terminal(s)) {live.push_back(std::move(s));continue;}
            Frame top=s.stack.back();s.stack.pop_back();
            if(const auto* emit=std::get_if<Emit>(&top)) {
                if(emit->offset==emit->bytes.size()) pending.push_back(std::move(s));
                else {s.stack.push_back(top);live.push_back(std::move(s));}
            } else if(const auto* domain=std::get_if<Domain>(&top)) {
                if(program->domains[domain->id].accepting[domain->state]) pending.push_back(s);
                s.stack.push_back(top);live.push_back(std::move(s));
            } else if(std::holds_alternative<Limit>(top)) pending.push_back(std::move(s));
            else if(std::holds_alternative<PopObject>(top)) {s.objects.pop_back();pending.push_back(std::move(s));}
            else if(const auto* a=std::get_if<Array>(&top)) {
                const auto& p=*a->node;size_t lower=p.at("min_items").get<size_t>();
                size_t upper=p.at("max_items").is_null()?maximum:p.at("max_items").get<size_t>();
                if(a->index>=lower) {State end=s;push(end,"]");pending.push_back(std::move(end));}
                bool has_item=op(p)=="tuple"?(a->index<p.at("prefix").size() || !p.at("tail").is_null()):!p.at("item").is_null();
                if(a->index<upper && has_item) {
                    s.stack.push_back(Array{a->node,a->index+1});s.stack.push_back(Plan{&item(p,a->index)});
                    if(a->index) push(s,",");pending.push_back(std::move(s));
                }
            } else if(const auto* o=std::get_if<Object>(&top)) {
                const auto& slots=o->node->at("slots");
                if(o->index==slots.size()) {pending.push_back(std::move(s));continue;}
                const auto& slot=slots[o->index];Object next=*o;++next.index;
                if(!o->required[o->index]) {
                    State omitted=s;Object skipped=next;skipped.omitted[o->index]=true;
                    omitted.stack.push_back(std::move(skipped));pending.push_back(std::move(omitted));
                }
                bool compatible=true;
                if(slot.contains("requires")) for(const auto& j:slot.at("requires")) {
                    size_t index=j.get<size_t>();if(next.omitted[index]) compatible=false;next.required[index]=true;
                }
                if(compatible) {
                    std::string name=(s.objects.at(o->scope)?",":"")+slot.at("name").dump()+":";
                    s.objects.at(o->scope)=true;s.stack.push_back(std::move(next));s.stack.push_back(Plan{&slot.at("plan")});
                    push(s,name);pending.push_back(std::move(s));
                }
            } else {
                const auto& frame=std::get<Plan>(top);const auto& p=*frame.node;std::string kind=op(p);
                if(p.contains("completion_max_bytes")) s.stack.push_back(Limit{output.size(),p.at("completion_max_bytes").get<size_t>()});
                if(program->domain_ids.contains(&p)) {
                    size_t cap=maximum;
                    if(p.contains("max_bytes") && !p.at("max_bytes").is_null()) cap=std::min(cap,p.at("max_bytes").get<size_t>());
                    s.stack.push_back(Domain{program->domain_ids.at(&p),0,0,cap});pending.push_back(std::move(s));
                } else if(kind=="finite" || kind=="literal_choices") {
                    const auto& values=p.at(kind=="finite"?"values":"wires");
                    for(const auto& value:values) {
                        std::string wire=kind=="finite"?value.dump():value.get<std::string>();State alternative=s;
                        if(frame.fragment) {
                            if(wire.size()<2 || wire.front()!='{' || wire.back()!='}') throw std::invalid_argument("STREAM_FRAGMENT_NOT_OBJECT");
                            wire=wire.substr(1,wire.size()-2);
                            if(!wire.empty()) {if(alternative.objects.at(frame.scope)) wire=","+wire;alternative.objects.at(frame.scope)=true;}
                        }
                        push(alternative,wire);pending.push_back(std::move(alternative));
                    }
                } else if(kind=="union" || kind=="dispatch") {
                    for(const auto& branch:p.at("branches")) {State alternative=s;alternative.stack.push_back(Plan{&branch.at("plan"),frame.fragment,frame.scope});pending.push_back(std::move(alternative));}
                } else if(kind=="call") {
                    s.stack.push_back(Plan{&artifact.at("procedures").at(p.at("procedure").get<size_t>()),frame.fragment,frame.scope});pending.push_back(std::move(s));
                } else if(kind=="array" || kind=="tuple") {
                    s.stack.push_back(Array{&p});push(s,"[");pending.push_back(std::move(s));
                } else if(kind=="object" || kind=="object_merge") {
                    if(!frame.fragment) {s.objects.push_back(false);s.stack.push_back(PopObject{});push(s,"}");}
                    if(kind=="object") {
                        Object object{&p,0,frame.fragment?frame.scope:s.objects.size()-1,{},std::vector<bool>(p.at("slots").size(),false)};
                        for(const auto& slot:p.at("slots")) object.required.push_back(slot.at("required").get<bool>());
                        s.stack.push_back(std::move(object));
                    } else {
                        const auto& parts=p.at("parts");
                        for(size_t i=parts.size();i-->0;) s.stack.push_back(Plan{&parts[i].at("plan"),true,frame.fragment?frame.scope:s.objects.size()-1});
                    }
                    if(!frame.fragment) push(s,"{");pending.push_back(std::move(s));
                }
            }
        }
    }
    bool byte(unsigned char c) {
        std::vector<State> next;
        for(auto state:live) {
            if(state.stack.empty()) continue;
            if(auto* emit=std::get_if<Emit>(&state.stack.back())) {
                if(static_cast<unsigned char>(emit->bytes[emit->offset])!=c) continue;
                ++emit->offset;
            } else if(auto* domain=std::get_if<Domain>(&state.stack.back())) {
                int q=program->domains[domain->id].transitions[domain->state][c];
                if(q<0 || domain->used==domain->maximum) continue;
                domain->state=static_cast<size_t>(q);++domain->used;
            } else throw std::logic_error("STREAM_FRONTIER_NOT_NORMALIZED");
            next.push_back(std::move(state));
        }
        output+=static_cast<char>(c);live=std::move(next);normalize();return !live.empty();
    }
public:
    explicit StreamFrontier(const Json& prepared):artifact(prepared),maximum(prepared.at("max_output_bytes").get<size_t>()) {
        preload(artifact.at("plan"),"/plan");preload(artifact.at("procedures"),"/procedures");
        State initial;initial.stack.push_back(Plan{&artifact.at("plan")});live.push_back(std::move(initial));normalize();
        if(live.empty()) throw std::invalid_argument("STREAM_INFEASIBLE_ARTIFACT");
    }
    const Json& domain_manifest() const {return program->domain_specs;}
    bool complete() const {return std::any_of(live.begin(),live.end(),terminal);}
    std::vector<unsigned char> bytes() const {return {output.begin(),output.end()};}
    bool accepts(const std::vector<unsigned char>& token) const {
        if(token.empty()) return false;
        auto copy=*this;for(unsigned char c:token) if(!copy.byte(c)) return false;return true;
    }
    bool accept(const std::vector<unsigned char>& token) {
        if(!accepts(token)) return false;
        for(unsigned char c:token) byte(c);return true;
    }
    size_t minimum_completion_bytes() const {
        size_t best=SIZE_MAX;
        for(const auto& state:live) {
            size_t total=0;for(const auto& frame:state.stack) total=add(total,frame_min(frame,state));
            best=std::min(best,total);
        }
        return best;
    }
    Json event() {
        std::vector<unsigned> allowed;
        while(true) {
            allowed.clear();
            for(unsigned c=0;c<256;++c) if(accepts({static_cast<unsigned char>(c)})) allowed.push_back(c);
            if(complete() || allowed.size()!=1) break;
            byte(static_cast<unsigned char>(allowed.front()));
        }
        return Json{{"status","need_stream_input"},{"protocol","json-byte-frontier-v1"},{"prefix_bytes",bytes()},{"allowed_bytes",allowed},
            {"can_finish",complete()},{"minimum_completion_bytes",minimum_completion_bytes()},{"live_continuations",live.size()}};
    }
    std::string finish() const {
        if(!complete()) throw std::invalid_argument("STREAM_INCOMPLETE");return output;
    }
};
