#pragma once
#include "stream_frontier.hpp"

// A local answer uses the existing constructor interpreter, never a flattened
// whole-document DFA. Immutable domain tables are prepared before the first hole.
class LocalAnswers {
    using Json=nlohmann::ordered_json;
    struct Prepared {
        Json artifact;
        StreamFrontier initial;
        Prepared(const Json& plan,size_t budget):artifact{{"plan",plan},{"procedures",Json::array()},
            {"max_output_bytes",budget}},initial(artifact) {}
    };
    std::map<const Json*,std::shared_ptr<Prepared>> prepared;
    std::shared_ptr<Prepared> missing;
    const Json* procedures=nullptr;
    bool scalar_reference(const Json& p) const {
        if(p.value("op",std::string{})=="call")
            return scalar_reference(procedures->at(p.at("procedure").get<size_t>()));
        if(p.value("op",std::string{})=="union") {
            for(const auto& b:p.at("branches")) if(!scalar_reference(b.at("plan"))) return false;
            return true;
        }
        return scalar(p);
    }
    Json inline_scalar(const Json& p) const {
        if(p.at("op")=="call") {
            Json body=inline_scalar(procedures->at(p.at("procedure").get<size_t>()));
            if(p.contains("completion_max_bytes")) body["completion_max_bytes"]=
                std::min(p.at("completion_max_bytes").get<size_t>(),body.value("completion_max_bytes",SIZE_MAX));
            return body;
        }
        Json result=p;
        if(p.at("op")=="union") for(auto& branch:result["branches"]) branch["plan"]=inline_scalar(branch.at("plan"));
        return result;
    }
    Json map_plan(const Json& p) const {
        Json result=p;
        if(p.at("op")=="object") result["additional_value"]=inline_scalar(p.at("additional_value"));
        else for(auto& domain:result["domains"]) domain["value"]=inline_scalar(domain.at("value"));
        return result;
    }
public:
    std::unique_ptr<StreamVocabulary> vocabulary;
    void set_procedures(const Json& values) {procedures=&values;}
    bool map(const Json& p) const {
        auto op=p.value("op",std::string{});
        if(op=="object") return p.at("slots").empty() && p.at("open").get<bool>() && scalar_reference(p.at("additional_value"));
        if(op=="dictionary") {
            for(const auto& domain:p.at("domains")) if(!scalar_reference(domain.at("value"))) return false;
            return true;
        }
        return false;
    }
    static bool scalar(const Json& p) {
        auto op=p.value("op",std::string{});
        if(op=="string" || op=="string_dfa" || op=="number" || op=="number_dfa" || op=="integer") return true;
        if(op=="canonical_dfa") return p.value("shape",std::string{})!="object" && p.value("shape",std::string{})!="array" && p.value("shape",std::string{})!="json";
        if(op=="finite") {for(const auto& v:p.at("values")) if(v.is_structured()) return false;return true;}
        if(op=="literal_choices") {for(const auto& v:p.at("wires")) if(Json::parse(v.template get<std::string>()).is_structured()) return false;return true;}
        if(op=="union") {for(const auto& b:p.at("branches")) if(!scalar(b.at("plan"))) return false;return true;}
        return false;
    }
    static bool list(const Json& p) {
        auto op=p.value("op",std::string{});
        if(op=="array") return p.at("item").is_null() || scalar(p.at("item"));
        if(op=="tuple") {
            for(const auto& item:p.at("prefix")) if(!scalar(item)) return false;
            return p.at("tail").is_null() || scalar(p.at("tail"));
        }
        if(op=="unique_array" || op=="matching_array") {
            for(const auto& value:p.at("values")) if(value.is_structured()) return false;return true;
        }
        if(op=="distinct_array") return scalar(p.at("item"));
        if(op=="partitioned_array") return
            (p.at("matching_item").is_null() || scalar(p.at("matching_item"))) &&
            (p.at("other_item").is_null() || scalar(p.at("other_item")));
        if(op=="distinct_matching_array") {
            for(const auto* key:{"matching_domain","other_domain"})
                if(!p.at(key).is_null() && !scalar(p.at(key).at("item"))) return false;
            return true;
        }
        return false;
    }
    void prepare(const Json& node,size_t budget) {
        if(node.is_object() && node.contains("op") && map(node)) {
            prepared[&node]=std::make_shared<Prepared>(map_plan(node),node.value("completion_max_bytes",budget));
            return;
        }
        if(node.is_object() && node.contains("op") && (scalar(node) || list(node))) {
            prepared[&node]=std::make_shared<Prepared>(node,node.value("completion_max_bytes",budget));
            return;
        }
        if(node.is_object()) for(auto it=node.begin();it!=node.end();++it) {
            if(it.key()!="transitions" && it.key()!="token_transitions" && it.key()!="wires" && it.key()!="values") prepare(it.value(),budget);
        } else if(node.is_array()) for(const auto& child:node) prepare(child,budget);
    }
    void prepare_missing() {
        Json plan={{"op","finite"},{"values",Json::array({Json{{"missing",true}}})},{"min_bytes",16}};
        missing=std::make_shared<Prepared>(plan,16);
    }
    std::vector<StreamFrontier> start(const Json& plan,size_t budget,bool allow_value,bool allow_missing) const {
        std::vector<StreamFrontier> result;
        if(allow_value) {
            auto value=prepared.at(&plan)->initial;
            if(value.restrict_budget(budget)) result.push_back(std::move(value));
        }
        if(allow_missing) result.push_back(missing->initial);
        return result;
    }
    Json describe(const Json& p) const {return constraints(map(p)?prepared.at(&p)->artifact.at("plan"):p);}
    static Json constraints(const Json& p) {
        auto op=p.at("op").get<std::string>();Json result=Json::object();
        if(op=="finite") result["enum"]=p.at("values");
        else if(op=="union") {
            result["anyOf"]=Json::array();
            for(const auto& branch:p.at("branches")) result["anyOf"].push_back(constraints(branch.at("plan")));
        }
        else if(op=="string" || op=="string_dfa") {
            result["type"]="string";
            if(p.contains("pattern")) result["pattern"]=p.at("pattern");
            if(p.contains("min_chars")) result["minLength"]=p.at("min_chars");
            if(p.contains("max_chars") && !p.at("max_chars").is_null()) result["maxLength"]=p.at("max_chars");
        } else if(op=="number" || op=="number_dfa") result["type"]=p.value("integer",false)?"integer":"number";
        else if(op=="object" || op=="dictionary") {
            result["type"]="object";
            if(p.contains("completion_max_properties")) result["maxProperties"]=p.at("completion_max_properties");
            if(op=="object") result["additionalProperties"]=constraints(p.at("additional_value"));
        }
        else if(list(p)) {
            result["type"]="array";
            if(p.contains("min_items")) result["minItems"]=p.at("min_items");
            if(p.contains("max_items")) result["maxItems"]=p.at("max_items");
            if(p.contains("item") && !p.at("item").is_null()) result["items"]=constraints(p.at("item"));
            if(op=="unique_array" || op=="distinct_array" || op=="distinct_matching_array") result["uniqueItems"]=true;
            if(p.contains("min_contains")) result["minContains"]=p.at("min_contains");
            if(p.contains("max_contains")) result["maxContains"]=p.at("max_contains");
        }
        return result;
    }
};
