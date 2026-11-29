#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include "string_prefix.hpp"
using J=nlohmann::ordered_json;
int main(int argc,char** argv) {
    try {
        if(argc!=2) throw std::invalid_argument("Usage: string-prefix REQUEST_JSON");
        std::ifstream f(argv[1]); J r=J::parse(f);
        auto bound=[&](const char* name) {
            if(!r.at(name).is_number_integer() || r.at(name).get<int64_t>()<0) throw std::invalid_argument("Invalid bound");
            return r.at(name).get<size_t>();
        };
        StringPrefix prefix(bound("min_chars"),bound("max_chars"),bound("max_value_bytes"));
        J steps=J::array();
        for(const auto& chunk:r.at("chunks")) {
            std::string bytes;
            if(chunk.is_string()) bytes=chunk.get<std::string>();
            else if(chunk.is_array()) {
                for(const auto& b:chunk) {
                    if(!b.is_number_integer() || b.get<int64_t>()<0 || b.get<int64_t>()>255) throw std::invalid_argument("Invalid byte");
                    bytes+=static_cast<char>(b.get<unsigned>());
                }
            } else throw std::invalid_argument("Invalid chunk");
            bool accepted=prefix.consume(bytes);
            steps.push_back(J{{"accepted",accepted},{"complete",prefix.complete()},
                             {"characters",prefix.characters()},{"serialized_bytes",prefix.serialized_bytes()}});
        }
        std::cout<<J{{"status","ok"},{"steps",steps}}.dump()<<'\n';
    } catch(const std::exception& e) {
        std::cout<<J{{"status","error"},{"message",e.what()}}.dump()<<'\n'; return 1;
    }
}
