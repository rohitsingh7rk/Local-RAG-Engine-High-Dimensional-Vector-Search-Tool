#pragma once
// Small dependency-free JSON reader for the HTTP API. Rejects malformed input.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <map>
#include <vector>
#include <cctype>
#include <utility>

namespace vljson {
struct Value {
    enum Kind { Null, Boolean, Number, String, Array, Object } kind = Null;
    double number = 0;
    std::string str;
    std::vector<Value> array;
    std::map<std::string, Value> object;
    const Value* get(const std::string& key) const {
        auto it = object.find(key);
        return kind == Object && it != object.end() ? &it->second : nullptr;
    }
};
class Parser {
    const std::string& s;
    size_t p = 0;
    [[noreturn]] void bad() const { throw std::invalid_argument("Invalid JSON"); }
    void ws() { while (p < s.size() && (s[p]==' ' || s[p]=='\t' || s[p]=='\r' || s[p]=='\n')) ++p; }
    bool take(char c) { ws(); if (p < s.size() && s[p]==c) { ++p; return true; } return false; }
    void need(char c) { if (!take(c)) bad(); }
    uint32_t hex4() {
        uint32_t x = 0;
        for (int i=0;i<4;++i) {
            if (p>=s.size()) bad();
            char c=s[p++]; int digit=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:c>='A'&&c<='F'?c-'A'+10:-1;
            if (digit<0) bad();
            x=(x<<4)|static_cast<unsigned>(digit);
        }
        return x;
    }
    static void utf8(std::string& o,uint32_t x) {
        if(x<=0x7f) o+=static_cast<char>(x);
        else if(x<=0x7ff) {o+=static_cast<char>(0xc0|(x>>6));o+=static_cast<char>(0x80|(x&63));}
        else if(x<=0xffff) {o+=static_cast<char>(0xe0|(x>>12));o+=static_cast<char>(0x80|((x>>6)&63));o+=static_cast<char>(0x80|(x&63));}
        else {o+=static_cast<char>(0xf0|(x>>18));o+=static_cast<char>(0x80|((x>>12)&63));o+=static_cast<char>(0x80|((x>>6)&63));o+=static_cast<char>(0x80|(x&63));}
    }
    std::string string() {
        need('"'); std::string o;
        while(p<s.size()) {
            unsigned char c=s[p++];
            if(c=='"') return o;
            if(c<0x20) bad();
            if(c!='\\') {o+=static_cast<char>(c);continue;}
            if(p>=s.size()) bad();
            switch(s[p++]) {
                case '"':o+='"';break;case '\\':o+='\\';break;case '/':o+='/';break;
                case 'b':o+='\b';break;case 'f':o+='\f';break;case 'n':o+='\n';break;case 'r':o+='\r';break;case 't':o+='\t';break;
                case 'u': {uint32_t x=hex4();
                    if(x>=0xd800&&x<=0xdbff) {if(p+2>s.size()||s[p++]!='\\'||s[p++]!='u')bad();uint32_t y=hex4();if(y<0xdc00||y>0xdfff)bad();x=0x10000+((x-0xd800)<<10)+(y-0xdc00);}
                    else if(x>=0xdc00&&x<=0xdfff)bad();
                    utf8(o,x);break;}
                default:bad();
            }
        }
        bad();
    }
    bool digit() const {return p<s.size()&&s[p]>='0'&&s[p]<='9';}
    double number() {
        size_t a=p;
        if(p<s.size()&&s[p]=='-')++p;
        if(p<s.size()&&s[p]=='0')++p;
        else {if(!digit())bad();while(digit())++p;}
        if(p<s.size()&&s[p]=='.'){++p;if(!digit())bad();while(digit())++p;}
        if(p<s.size()&&(s[p]=='e'||s[p]=='E')){++p;if(p<s.size()&&(s[p]=='+'||s[p]=='-'))++p;if(!digit())bad();while(digit())++p;}
        auto text=s.substr(a,p-a); char* end=nullptr;
        double n=std::strtod(text.c_str(),&end);
        if(end!=text.c_str()+text.size()||!std::isfinite(n))bad();
        return n;
    }
    Value value(int depth) {
        if(depth>40)bad();
        ws();if(p>=s.size())bad();
        Value v;
        if(s[p]=='"'){v.kind=Value::String;v.str=string();}
        else if(take('{')){v.kind=Value::Object;if(!take('}')){do{auto k=string();need(':');if(!v.object.emplace(k,value(depth+1)).second)bad();}while(take(','));need('}');}}
        else if(take('[')){v.kind=Value::Array;if(!take(']')){do{v.array.push_back(value(depth+1));}while(take(','));need(']');}}
        else if(s.compare(p,4,"null")==0){p+=4;}
        else if(s.compare(p,4,"true")==0){p+=4;v.kind=Value::Boolean;v.number=1;}
        else if(s.compare(p,5,"false")==0){p+=5;v.kind=Value::Boolean;}
        else {v.kind=Value::Number;v.number=number();}
        return v;
    }
public:
    explicit Parser(const std::string& input):s(input){}
    Value parse(){auto v=value(0);ws();if(p!=s.size())bad();return v;}
};
inline Value parse(const std::string& s){return Parser(s).parse();}
inline std::string str(const Value& v,const std::string& key) {
    auto x=v.get(key);if(!x||x->kind!=Value::String)throw std::invalid_argument("Missing or invalid "+key);
    return x->str;
}
inline int integer(const Value& v,const std::string& key,int def,int lo,int hi) {
    auto x=v.get(key);if(!x)return def;
    if(x->kind!=Value::Number||x->number<lo||x->number>hi||std::floor(x->number)!=x->number)
        throw std::invalid_argument("Invalid "+key);
    return static_cast<int>(x->number);
}
inline std::vector<float> vector(const Value& v) {
    if(v.kind!=Value::Array||v.array.empty()||v.array.size()>4096)throw std::invalid_argument("Invalid vector");
    std::vector<float> out;out.reserve(v.array.size());
    for(auto& n:v.array) {
        if(n.kind!=Value::Number||!std::isfinite(n.number)||std::abs(n.number)>1e6)
            throw std::invalid_argument("Invalid vector component");
        out.push_back(static_cast<float>(n.number));
    }
    return out;
}
}
