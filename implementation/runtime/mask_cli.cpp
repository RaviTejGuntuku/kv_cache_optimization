#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include "finite_mask.hpp"
#include "count_mask.hpp"
#include "number_mask.hpp"
#include "integer_mask.hpp"
#include "string_mask.hpp"
#include "string_length_dfa.hpp"
#include "table_dfa_mask.hpp"
using J=nlohmann::ordered_json;
template<class Mask>
J execute(const Mask& mask,const J& request,const std::vector<std::string>& vocabulary,size_t eos,size_t budget,size_t initial_state=0) {
    size_t state=initial_state, remaining=budget; std::string wire;
    for(const auto& entry:request.at("tokens")) {
        if(!entry.is_number_integer() || entry.get<int64_t>()<0 || mask.finished(state))
            throw std::invalid_argument("Invalid token sequence");
        size_t token=entry.get<size_t>();
        state=mask.advance(state,token,remaining);
        --remaining;
        if(token!=eos) wire+=vocabulary.at(token);
    }
    J result={{"status",mask.finished(state)?"complete":"pending"},{"remaining_tokens",remaining}};
    result["wire_bytes"]=std::vector<unsigned char>(wire.begin(),wire.end());
    try { (void)J(wire).dump(); result["wire"]=wire; }
    catch(const J::type_error&) { result["wire"]=nullptr; } // Partial UTF-8 token boundary.
    result["allowed"]=mask.finished(state)?std::vector<size_t>{}:mask.allowed(state,remaining);
    if(!mask.finished(state) && result["allowed"].empty()) result["status"]="no_completion_within_limits";
    return result;
}
int main(int argc,char** argv) {
    try {
        if(argc!=2) throw std::invalid_argument("Usage: finite-mask REQUEST_JSON");
        std::ifstream file(argv[1]); J request=J::parse(file);
        std::vector<std::string> vocabulary;
        for(const auto& token:request.at("vocabulary")) {
            if(token.is_string()) vocabulary.push_back(token.get<std::string>());
            else if(token.is_array()) {
                std::string bytes;
                for(const auto& byte:token) {
                    if(!byte.is_number_integer() || byte.get<int64_t>()<0 || byte.get<int64_t>()>255)
                        throw std::invalid_argument("Expected token bytes in 0..255");
                    bytes+=static_cast<char>(byte.get<unsigned int>());
                }
                vocabulary.push_back(bytes);
            } else throw std::invalid_argument("Expected token text or byte array");
        }
        auto integer=[&](const char* key) {
            const auto& value=request.at(key);
            if(!value.is_number_integer()) throw std::invalid_argument("Expected integer bound or token ID");
            return value.get<int64_t>();
        };
        auto eos=integer("eos_id"), budget=integer("max_tokens");
        if(eos<0 || budget<0) throw std::invalid_argument("Negative EOS or budget");
        J result;
        if(request.value("kind",std::string("finite"))=="count") {
            auto lower=integer("min_count"), upper=integer("max_count");
            if(lower<0 || upper<0) throw std::invalid_argument("Negative count bound");
            CountMask mask(lower,upper,vocabulary,eos);
            result=execute(mask,request,vocabulary,eos,budget);
            result["automaton_states"]=mask.state_count();
        } else if(request.value("kind",std::string("finite"))=="number") {
            auto bytes=integer("max_value_bytes");
            if(bytes<0) throw std::invalid_argument("Negative byte limit");
            auto compiled=request.contains("compiled_max_bytes")?integer("compiled_max_bytes"):bytes;
            if(compiled<0) throw std::invalid_argument("Negative compiled byte limit");
            if(request.value("integer",false)) {
                IntegerMask mask(compiled,vocabulary,eos);
                result=execute(mask,request,vocabulary,eos,budget,mask.initial_state(bytes));
            } else {
                NumberMask mask(compiled,vocabulary,eos);
                result=execute(mask,request,vocabulary,eos,budget,mask.initial_state(bytes));
            }
        } else if(request.value("kind",std::string("finite"))=="string") {
            auto bytes=integer("max_value_bytes");
            auto compiled=request.contains("compiled_max_bytes")?integer("compiled_max_bytes"):bytes;
            if(bytes<0 || compiled<0) throw std::invalid_argument("Negative byte limit");
            if((request.contains("min_chars") && integer("min_chars")!=0) ||
               (request.contains("max_chars") && !request.at("max_chars").is_null()))
            {
                auto low=request.contains("min_chars")?integer("min_chars"):0;
                auto high=request.contains("max_chars") && !request.at("max_chars").is_null()?integer("max_chars"):INT64_MAX;
                if(low<0 || high<0) throw std::invalid_argument("Negative character limit");
                TableDfaMask mask(string_length_dfa(low,high==INT64_MAX?SIZE_MAX:static_cast<size_t>(high),compiled),compiled,vocabulary,eos);
                result=execute(mask,request,vocabulary,eos,budget,mask.initial_state(bytes));
            } else {
                StringMask mask(compiled,vocabulary,eos);
                result=execute(mask,request,vocabulary,eos,budget,mask.initial_state(bytes));
            }
        } else if(request.value("kind",std::string("finite"))=="finite") {
            FiniteMask mask(request.at("values").get<std::vector<std::string>>(),vocabulary,eos);
            result=execute(mask,request,vocabulary,eos,budget);
        } else throw std::invalid_argument("Unknown mask kind");
        std::cout<<result.dump()<<'\n';
    } catch(const std::exception& e) {
        std::cout<<J{{"status","error"},{"message",e.what()}}.dump()<<'\n'; return 1;
    }
}
