#include <fstream>
#include <iostream>
#include <map>
#include <list>
#include "mask_session.hpp"
#include "mask_persistence.hpp"
#include "stream_frontier.hpp"
using J=MaskJson;
int main(int argc,char** argv) {
    try {
        if(argc<2 || argc>3) throw std::invalid_argument("Usage: mask-server VOCABULARY_JSON [CACHE_ENTRIES]");
        size_t cache_capacity=32;
        if(argc==3) {
            auto capacity=J::parse(argv[2]);
            cache_capacity=mask_bound(J{{"capacity",capacity}},"capacity");
        }
        std::ifstream file(argv[1]);
        auto vocabulary=std::make_shared<MaskVocabulary>(J::parse(file));
        std::map<std::string,std::shared_ptr<const MaskDomain>> domains;
        std::map<std::string,MaskSession> sessions;
        // Cache only immutable preparation. Domain aliases and live sessions own
        // their references independently, so eviction cannot invalidate a request.
        struct CachedDomain {
            std::shared_ptr<const MaskDomain> domain;
            std::list<std::string>::iterator recency;
        };
        std::list<std::string> recency;
        std::map<std::string,CachedDomain> cache;
        size_t cache_hits=0,cache_misses=0,cache_evictions=0;
        size_t generation=0;
        bool sealed=false;
        std::unique_ptr<StreamVocabulary> frontier_vocabulary;
        std::array<bool,256> byte_fallback{};
        for(size_t i=0;i<vocabulary->bytes.size();++i)
            if(i!=vocabulary->eos && vocabulary->bytes[i].size()==1)
                byte_fallback[static_cast<unsigned char>(vocabulary->bytes[i][0])]=true;
        std::string line;
        while(std::getline(std::cin,line)) {
            J response;
            try {
                J request=J::parse(line);
                auto op=request.at("op").get<std::string>(), id=request.at("id").get<std::string>();
                if(id.empty()) throw std::invalid_argument("Empty identifier");
                if(op=="compile") {
                    if(sealed) throw std::invalid_argument("AOT_MASK_REGISTRY_SEALED");
                    if(domains.contains(id)) throw std::invalid_argument("DUPLICATE_DOMAIN");
                    // Object member order does not affect a mask specification. Keep
                    // every value, including byte bounds, in the key. Vocabulary
                    // and implementation identity are fixed by this server process.
                    auto key=nlohmann::json(request.at("spec")).dump();
                    auto found=cache.find(key);
                    bool hit=found!=cache.end();
                    std::shared_ptr<const MaskDomain> domain;
                    if(hit) {
                        domain=found->second.domain;
                        recency.splice(recency.begin(),recency,found->second.recency);
                        ++cache_hits;
                    } else {
                        domain=std::make_shared<MaskDomain>(request.at("spec"),vocabulary);
                        ++cache_misses;
                        if(cache_capacity) {
                            if(cache.size()==cache_capacity) {
                                cache.erase(recency.back()); recency.pop_back(); ++cache_evictions;
                            }
                            recency.push_front(key);
                            cache.emplace(key,CachedDomain{domain,recency.begin()});
                        }
                    }
                    domains.emplace(id,std::move(domain)); response={{"status","compiled"},{"cache_hit",hit}};
                } else if(op=="probe_frontier_tokens") {
                    if(sealed) throw std::invalid_argument("AOT_MASK_REGISTRY_SEALED");
                    if(!frontier_vocabulary) {
                        std::vector<std::vector<unsigned char>> wires;
                        for(const auto& wire:vocabulary->bytes) wires.emplace_back(wire.begin(),wire.end());
                        frontier_vocabulary=std::make_unique<StreamVocabulary>(wires,std::vector<size_t>{vocabulary->eos});
                    }
                    if(frontier_vocabulary->byte_coverage()!=256) throw std::invalid_argument("TOKEN_PROOF_REQUIRES_BYTE_FALLBACK");
                    StreamFrontier frontier(request.at("artifact"));
                    size_t tokens=mask_bound(request,"max_tokens");
                    auto allowed=frontier.mask(*frontier_vocabulary,tokens);
                    bool feasible=(tokens && frontier.complete()) || std::any_of(allowed.begin(),allowed.end(),[](bool b){return b;});
                    response={{"status","token_frontier_proof"},{"feasible",feasible},{"max_tokens",tokens},
                        {"oracle","token-edge-plus-byte-fallback-suffix"}};
                } else if(op=="export_registry") {
                    if(!sealed) throw std::invalid_argument("AOT_MASK_REGISTRY_NOT_SEALED");
                    J records=J::object();
                    records.get_ref<J::object_t&>().reserve(domains.size());
                    for(const auto& [name,domain]:domains)records[name]=MaskPersistence::domain(*domain);
                    J registry=J::object();registry.get_ref<J::object_t&>().reserve(3);
                    registry["version"]=2;
                    registry["vocabulary"]=MaskPersistence::vocabulary(*vocabulary);
                    registry["domains"]=std::move(records);
                    response=J::object();response.get_ref<J::object_t&>().reserve(2);
                    response["status"]="exported";response["registry"]=std::move(registry);
                } else if(op=="import_registry") {
                    if(sealed || !domains.empty() || !sessions.empty()) throw std::invalid_argument("MASK_IMPORT_REQUIRES_EMPTY_REGISTRY");
                    const auto& registry=request.at("registry");
                    if((registry.at("version")!=1 && registry.at("version")!=2) || registry.at("vocabulary")!=MaskPersistence::vocabulary(*vocabulary)) throw std::invalid_argument("INCOMPATIBLE_MASK_ARTIFACT");
                    const auto& records=registry.at("domains");if(!records.is_object())throw std::invalid_argument("INVALID_MASK_ARTIFACT");
                    std::map<std::string,std::shared_ptr<const MaskDomain>> restored;
                    for(auto it=records.begin();it!=records.end();++it) {
                        if(it.key().empty())throw std::invalid_argument("INVALID_MASK_ARTIFACT");
                        restored.emplace(it.key(),MaskPersistence::domain(it.value(),vocabulary));
                    }
                    domains=std::move(restored);sealed=true;
                    response={{"status","imported"},{"sealed",true},{"domains",domains.size()}};
                } else if(op=="seal") {
                    sealed=true;response={{"status","sealed"},{"domains",domains.size()}};
                } else if(op=="vocabulary_profile") {
                    response={{"status","ok"},{"byte_complete",std::all_of(byte_fallback.begin(),byte_fallback.end(),[](bool b){return b;})},
                        {"eos_id",vocabulary->eos},{"vocabulary_size",vocabulary->bytes.size()}};
                } else if(op=="describe_string_dfa") {
                    if(sealed) throw std::invalid_argument("AOT_MASK_REGISTRY_SEALED");
                    response={{"status","ok"},{"byte_dfa",string_length_dfa(0,SIZE_MAX,2)}};
                } else if(op=="cache_stats") {
                    response={{"status","ok"},{"entries",cache.size()},{"capacity",cache_capacity},
                        {"hits",cache_hits},{"misses",cache_misses},{"evictions",cache_evictions}};
                } else if(op=="start") {
                    if(sessions.contains(id)) throw std::invalid_argument("DUPLICATE_SESSION");
                    auto domain=domains.at(request.at("domain").get<std::string>());
                    auto bytes=request.contains("max_value_bytes")?mask_bound(request,"max_value_bytes"):domain->default_bytes;
                    MaskSession session(domain,mask_bound(request,"max_tokens"),bytes,++generation,
                        request.value("excluded_wires",std::vector<std::string>{}));
                    response=session.snapshot(); sessions.emplace(id,std::move(session));
                } else if(op=="inspect") response=sessions.at(id).snapshot();
                else if(op=="accept") {
                    auto& session=sessions.at(id);
                    session.accept(mask_bound(request,"token"),mask_bound(request,"position"),mask_bound(request,"generation")); response=session.snapshot();
                } else if(op=="cancel") {
                    sessions.at(id).check_generation(mask_bound(request,"generation"));
                    sessions.erase(id);
                    response={{"status","cancelled"}};
                } else if(op=="drop") {
                    if(!domains.erase(id)) throw std::invalid_argument("UNKNOWN_DOMAIN");
                    response={{"status","dropped"}};
                } else throw std::invalid_argument("Unknown operation");
            } catch(const std::exception& e) { response={{"status","error"},{"message",e.what()}}; }
            std::cout<<response.dump()<<std::endl;
        }
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n'; return 1;
    }
}
