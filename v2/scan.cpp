// Match 32-byte prefixes from the evaluation sets without exporting their text.
#include <cstdint>
#include <unordered_set>
#include <fstream>
static std::unordered_set<uint64_t> keys;
static bool filter[1<<20];
static uint64_t power=1;
extern "C" void init(const char* file) {
    std::ifstream in(file);
    uint64_t h;
    while (in>>h) {
        keys.insert(h);
        filter[(h^(h>>32))&1048575]=true;
    }
    power=1;
    for(int i=0;i<32;++i) power*=257;
}
extern "C" int overlap(const unsigned char* p, int n) {
    if(n<32) return 0;
    uint64_t h=0;
    for(int i=0;i<32;++i) h=h*257+p[i];
    for(int i=32;;++i) {
        if(filter[(h^(h>>32))&1048575] && keys.count(h)) return 1;
        if(i==n) return 0;
        h=h*257+p[i]-power*p[i-32];
    }
}
