"""Native strict exclusion masks: precompiled capacity, no request-local DP."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
DRIVER = r'''
#include "excluded_dfa_mask.hpp"
#include <iostream>
#include <set>

using J=nlohmann::ordered_json;
void require(bool condition,const char* message) {
    if(!condition) throw std::runtime_error(message);
}
J language() {
    std::vector<std::vector<int>> rows(2,std::vector<int>(256,-1));
    rows[0]['a']=0;rows[0]['b']=1;
    return J{{"transitions",rows},{"accepting",{false,true}}};
}
std::vector<std::string> vocabulary() {
    std::vector<std::string> result;
    for(size_t b=0;b<256;++b) result.emplace_back(1,static_cast<char>(b));
    result.push_back("");result.push_back("aa");result.push_back("ab");
    result.push_back("aab");result.push_back("a"); // duplicate token spelling
    return result;
}
void compare(const ExcludedDfaMask& old,const ExcludedDfaMask& strict,
             size_t a,size_t b,size_t tokens,const std::vector<std::string>& vocab,
             std::string wire,std::set<std::string>& words) {
    const auto x=old.allowed(a,tokens),y=strict.allowed(b,tokens);
    require(x==y,"Prepared mask lost or added a tokenization");
    for(auto token:y) {
        const auto next=strict.advance(b,token,tokens);
        const auto old_next=old.advance(a,token,tokens);
        if(strict.finished(next)) {
            require(token==256 && old.finished(old_next),"Incorrect terminal state");
            words.insert(wire);
        } else {
            require(tokens>1,"Nonterminal exhausted token bound");
            compare(old,strict,old_next,next,tokens-1,vocab,wire+vocab[token],words);
        }
    }
}
int main(int argc,char** argv) {
    try {
        const std::string test=argc>1?argv[1]:"equivalence";
        auto vocab=vocabulary();
        if(test=="fallback") {
            auto missing=vocab;missing[42]="";
            bool rejected=false;
            try {TableDfaMask bad(language(),4,missing,256,true);}
            catch(const std::invalid_argument& e) {rejected=std::string(e.what())=="AOT_EXCLUSIONS_REQUIRE_BYTE_FALLBACK";}
            require(rejected,"Incomplete byte vocabulary was not rejected AOT");
        } else {
            TableDfaMask old_base(language(),4,vocab,256);
            TableDfaMask strict_base(language(),4,vocab,256,true);
            require(strict_base.aot_exclusions_prepared(),"Capacity metadata missing");
            require(!old_base.aot_exclusions_prepared(),"Legacy mode changed");
            if(test=="equivalence") {
                const std::vector<std::string> all={"b","ab","aab","aaab"};
                for(size_t bits=0;bits<16;++bits) {
                    std::vector<std::string> excluded={"outside-domain","aaaaab"};
                    for(size_t i=0;i<all.size();++i) if(bits&(1<<i)) excluded.push_back(all[i]);
                    ExcludedDfaMask old(old_base,excluded,vocab),strict(strict_base,excluded,vocab);
                    for(size_t bytes=0;bytes<=4;++bytes) {
                        std::set<std::string> observed,expected;
                        compare(old,strict,old.initial_state(bytes),strict.initial_state(bytes),bytes+1,vocab,"",observed);
                        for(size_t i=0;i<all.size();++i)
                            if(!(bits&(1<<i)) && all[i].size()<=bytes) expected.insert(all[i]);
                        require(observed==expected,"Exclusion language differs from exact set subtraction");
                    }
                }
            } else if(test=="adversary") {
                ExcludedDfaMask mask(strict_base,{"b","ab"},vocab);
                size_t state=mask.initial_state(4),remaining=5,steps=0;
                while(!mask.finished(state)) {
                    auto allowed=mask.allowed(state,remaining);
                    require(!allowed.empty(),"Adversarial path reached an empty mask");
                    auto chosen=allowed.front();
                    // Prefer one-byte a: it delays completion as much as possible.
                    if(std::find(allowed.begin(),allowed.end(),size_t('a'))!=allowed.end()) chosen='a';
                    else for(auto token:allowed) if(token!=256) {chosen=token;break;}
                    state=mask.advance(state,chosen,remaining--);++steps;
                    require(steps<=5,"Adversarial model failed to terminate");
                }
                require(steps==5,"Adversarial path did not exercise maximum length");
                bool rejected=false;
                try {(void)mask.allowed(mask.initial_state(4),4);}
                catch(const std::invalid_argument& e) {rejected=std::string(e.what())=="AOT_EXCLUSION_TOKEN_BUDGET_TOO_SMALL";}
                require(rejected,"Uncertified token allowance accepted");
            } else if(test=="duplicate") {
                bool rejected=false;
                try {ExcludedDfaMask bad(strict_base,{"ab","ab"},vocab);}
                catch(const std::invalid_argument&) {rejected=true;}
                require(rejected,"Duplicate exclusions not detected");
            } else throw std::runtime_error("Unknown test");
        }
        std::cout<<"PASS "<<test<<"\n";
    } catch(const std::exception& error) {std::cerr<<error.what()<<"\n";return 1;}
}
'''


class AotExclusions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        (root/'driver.cpp').write_text(DRIVER)
        (root/'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.20)\nproject(aot_exclusion_test LANGUAGES CXX)\n'
            'find_package(nlohmann_json 3.12 REQUIRED)\nadd_executable(driver driver.cpp)\n'
            'target_compile_features(driver PRIVATE cxx_std_20)\n'
            f'target_include_directories(driver PRIVATE "{ROOT / "implementation/runtime"}")\n'
            'target_link_libraries(driver PRIVATE nlohmann_json::nlohmann_json)\n')
        subprocess.run(['cmake','-S',str(root),'-B',str(root/'build')], check=True, capture_output=True, text=True)
        subprocess.run(['cmake','--build',str(root/'build'),'-j2'], check=True, capture_output=True, text=True)
        cls.driver = root/'build/driver'

    def run_native(self, name):
        result = subprocess.run([str(self.driver), name], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_all_bounded_subtractions_and_tokenizations(self):
        self.run_native('equivalence')

    def test_adversarial_continuation_and_budget_precondition(self):
        self.run_native('adversary')

    def test_tokenizer_fallback_required_before_generation(self):
        self.run_native('fallback')

    def test_duplicate_exclusions_remain_invalid(self):
        self.run_native('duplicate')
