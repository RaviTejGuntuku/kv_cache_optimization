#pragma once
#include <nlohmann/json.hpp>
#include <memory>
#include <variant>
#include <optional>
#include <type_traits>
#include "finite_mask.hpp"
#include "count_mask.hpp"
#include "number_mask.hpp"
#include "integer_mask.hpp"
#include "string_mask.hpp"
#include "string_length_dfa.hpp"
#include "bounded_string_mask.hpp"
#include "table_dfa_mask.hpp"
#include "excluded_dfa_mask.hpp"
using MaskJson=nlohmann::ordered_json;
inline size_t mask_bound(const MaskJson& object,const char* key) {
    const auto& value=object.at(key);
    if(!value.is_number_integer() || value.get<int64_t>()<0) throw std::invalid_argument("Expected nonnegative integer");
    return value.get<size_t>();
}
struct MaskVocabulary {
    std::vector<std::string> bytes;
    size_t eos;
    explicit MaskVocabulary(const MaskJson& config):eos(mask_bound(config,"eos_id")) {
        for(const auto& token:config.at("vocabulary")) {
            if(token.is_string()) bytes.push_back(token.get<std::string>());
            else if(token.is_array()) {
                std::string value;
                for(const auto& b:token) {
                    if(!b.is_number_integer() || b.get<int64_t>()<0 || b.get<int64_t>()>255) throw std::invalid_argument("Invalid token byte");
                    value+=static_cast<char>(b.get<unsigned>());
                }
                bytes.push_back(value);
            } else throw std::invalid_argument("Invalid vocabulary entry");
        }
        if(eos>=bytes.size()) throw std::invalid_argument("Invalid EOS ID");
    }
};
struct MaskDomain {
    using Mask=std::variant<FiniteMask,CountMask,NumberMask,IntegerMask,StringMask,TableDfaMask,BoundedStringMask>;
    std::shared_ptr<const MaskVocabulary> vocabulary;
    size_t default_bytes;
    Mask mask;
    static Mask build(const MaskJson& spec,const MaskVocabulary& vocab) {
        auto kind=spec.at("kind").get<std::string>();
        if(kind=="finite") return FiniteMask(spec.at("values").get<std::vector<std::string>>(),vocab.bytes,vocab.eos);
        if(kind=="count") return CountMask(mask_bound(spec,"min_count"),mask_bound(spec,"max_count"),vocab.bytes,vocab.eos);
        auto limit=mask_bound(spec,"max_value_bytes");
        if(kind=="dfa") return TableDfaMask(spec.at("byte_dfa"),limit,vocab.bytes,vocab.eos,
                                          spec.value("prepare_exclusions",false));
        if(kind=="number") {
            if(spec.value("integer",false)) return IntegerMask(limit,vocab.bytes,vocab.eos);
            return NumberMask(limit,vocab.bytes,vocab.eos);
        }
        if(kind=="string") {
            if((!spec.contains("min_chars") || mask_bound(spec,"min_chars")==0) &&
               spec.contains("max_chars") && !spec.at("max_chars").is_null())
                return BoundedStringMask(mask_bound(spec,"max_chars"),limit,vocab.bytes,vocab.eos);
            if((spec.contains("min_chars") && mask_bound(spec,"min_chars")!=0) ||
               (spec.contains("max_chars") && !spec.at("max_chars").is_null()))
                return TableDfaMask(string_length_dfa(spec.contains("min_chars")?mask_bound(spec,"min_chars"):0,
                    spec.contains("max_chars") && !spec.at("max_chars").is_null()?mask_bound(spec,"max_chars"):SIZE_MAX,limit),limit,vocab.bytes,vocab.eos);
            return StringMask(limit,vocab.bytes,vocab.eos);
        }
        throw std::invalid_argument("Unsupported mask kind");
    }
    MaskDomain(const MaskJson& spec,std::shared_ptr<const MaskVocabulary> vocab):
        vocabulary(std::move(vocab)),default_bytes(spec.contains("max_value_bytes")?mask_bound(spec,"max_value_bytes"):0),mask(build(spec,*vocabulary)) {}
    MaskDomain(std::shared_ptr<const MaskVocabulary> vocab,size_t bytes,Mask prepared):
        vocabulary(std::move(vocab)),default_bytes(bytes),mask(std::move(prepared)) {}
    size_t initial(size_t bytes) const {
        return std::visit([&](const auto& value)->size_t {
            using T=std::decay_t<decltype(value)>;
            if constexpr(std::is_same_v<T,NumberMask> || std::is_same_v<T,IntegerMask> || std::is_same_v<T,StringMask> || std::is_same_v<T,TableDfaMask> || std::is_same_v<T,BoundedStringMask>) return value.initial_state(bytes);
            else { if(bytes) throw std::invalid_argument("Byte override unavailable for this domain"); return 0; }
        },mask);
    }
};
class MaskSession {
    std::shared_ptr<const MaskDomain> domain;
    size_t state,remaining,generation,position=0;
    std::string wire;
    std::optional<ExcludedDfaMask> exclusion;
    template<class F> auto evaluate(F f) const {
        if(exclusion) return f(*exclusion);
        return std::visit(f,domain->mask);
    }
public:
    MaskSession(std::shared_ptr<const MaskDomain> d,size_t tokens,size_t bytes,size_t epoch,
                const std::vector<std::string>& excluded={}):
        domain(std::move(d)),state(domain->initial(bytes)),remaining(tokens),generation(epoch) {
        if(!excluded.empty()) {
            const auto* base=std::get_if<TableDfaMask>(&domain->mask);
            if(!base) throw std::invalid_argument("Word exclusions require a table DFA");
            exclusion.emplace(*base,excluded,domain->vocabulary->bytes);
            state=exclusion->initial_state(bytes);
        }
    }
    MaskJson snapshot() const {
        bool complete=evaluate([&](const auto& m){return m.finished(state);});
        auto allowed=complete?std::vector<size_t>{}:evaluate([&](const auto& m){return m.allowed(state,remaining);});
        MaskJson result={{"status",complete?"complete":allowed.empty()?"no_completion_within_limits":"pending"},
                         {"position",position},{"generation",generation},{"remaining_tokens",remaining},{"allowed",allowed},
                         {"wire_bytes",std::vector<unsigned char>(wire.begin(),wire.end())}};
        try { (void)MaskJson(wire).dump(); result["wire"]=wire; }
        catch(const MaskJson::type_error&) { result["wire"]=nullptr; }
        return result;
    }
    void check_generation(size_t expected) const {
        if(expected!=generation) throw std::invalid_argument("STALE_SESSION");
    }
    void accept(size_t token,size_t expected_position,size_t expected_generation) {
        check_generation(expected_generation);
        if(expected_position!=position) throw std::invalid_argument("STALE_RESPONSE");
        if(evaluate([&](const auto& m){return m.finished(state);})) throw std::invalid_argument("SESSION_COMPLETE");
        // Compute everything that can reject before mutating accepted state.
        auto next=evaluate([&](const auto& m){return m.advance(state,token,remaining);});
        if(token!=domain->vocabulary->eos) wire+=domain->vocabulary->bytes.at(token);
        state=next; --remaining; ++position;
    }
};
