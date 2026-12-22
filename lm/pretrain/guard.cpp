// A new library instance is used for each audit. Input buffers contain complete documents.
#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace {
using U = uint64_t;
constexpr U mul = 0x9E3779B97F4A7C15ULL;
constexpr int gram = 32;
std::unordered_set<U> held, documents;
std::vector<std::vector<uint32_t>> phrases[88000];

template<class F> void windows(const uint32_t *p, size_t n, F action) {
    U factor = 1, h = 0;
    for(int i=0; i<gram; ++i) factor *= mul;
    for(size_t i=0; i<n; ++i) {
        h = h * mul + (p[i]+1);
        if(i>=gram) h -= factor*(p[i-gram]+1);
        if(i+1>=gram) action(i+1-gram,h);
    }
}
}
extern "C" void hashes(const U *p, size_t n) {
    held.insert(p,p+n);
}
extern "C" void validation(const uint32_t *p, size_t n) {
    windows(p,n,[](size_t,U key){held.insert(key);});
}
extern "C" void phrase(const uint32_t *p, size_t n) {
    if(n && p[0]<88000) phrases[p[0]].emplace_back(p,p+n);
}
// A training block uses 2049 consecutive tokens, including the last target.
extern "C" int scan(const uint32_t *p, size_t n, uint8_t *bad, U *stats) {
    if(!n) return 0;
    auto mark = [&](size_t a, size_t b, uint8_t reason) {
        for(size_t i=(a?a-1:0)/2048; i<=(b-1)/2048; ++i) bad[i] |= reason;
    };
    for(size_t start=0; start<n;) {
        if(p[start]!=87997) return 1;
        U h=0;
        size_t end=start+1;
        while(end<n && p[end]<87997) {
            h=h*mul+(p[end]+1);
            for(const auto &v:phrases[p[end]]) {
                if(v.size()<=n-end && std::equal(v.begin(),v.end(),p+end)) {
                    mark(end,end+v.size(),4);
                    ++stats[3];
                }
            }
            ++end;
        }
        if(end==n || end==start+1 || p[end]!=87998) return 2;
        ++stats[0];
        if(!documents.insert(h).second) {
            mark(start,end+1,2);
            ++stats[1];
        }
        start=end+1;
    }
    windows(p,n,[&](size_t i,U h){
        if(held.count(h)) {mark(i,i+gram,1); ++stats[2];}
    });
    return 0;
}

// Recheck exactly what the loader returns, without deriving eligibility masks.
extern "C" U matches(const uint32_t *p, size_t rows) {
    U count=0;
    for (size_t i=0; i<rows; ++i,p+=2049) {
        windows(p,2049,[&](size_t,U h){count+=held.count(h);});
        for(size_t k=0;k<2049;++k) {
            if(p[k]>=88000) return ~U(0);
            for(const auto &v:phrases[p[k]]) {
                if(k+v.size()<=2049 && std::equal(v.begin(),v.end(),p+k)) ++count;
            }
        }
    }
    return count;
}
