// Count whitespace-delimited UTF-8 chunks and sampled two-word expressions.
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
using namespace std;
using Counts = unordered_map<string, uint32_t>;
static Counts singles, pairs;
extern "C" void count_doc(const char* data, int n, int sample) {
    int prev = -1;
    for (int i=0; i<n;) {
        int start=i;
        while (i<n && (unsigned char)data[i]<=32) ++i;
        if (i>start && i<n && data[i-1]==' ') --i;
        if (i>start) {
            if (i-start<=16) ++singles[string(data+start,i-start)];
            prev=-1;
        }
        if (i==n) break;
        start=i;
        if (data[i]==' ') ++i;
        while (i<n && (unsigned char)data[i]>32) ++i;
        if (i-start<=64) ++singles[string(data+start,i-start)];
        if (sample && prev>=0 && i-prev<=32 && data[start]==' ') {
            ++pairs[string(data+prev,i-prev)];
            // Punctuation often precedes a frequent word.
            if (start-prev>1 && string_view(",.;:!?").find(data[start-1])!=string_view::npos)
                ++pairs[string(data+start-1, i-start+1)];
        }
        prev=start;
    }
}

extern "C" int dump(const char* name) {
    ofstream f(name, ios::binary);
    for (auto table: {&singles, &pairs}) {
        for (auto& [word,n]: *table) {
            f.put(word.size());
            f.write(word.data(),word.size());
            f.write((char*)&n,4);
        }
        f.put(0);
        Counts().swap(*table);
    }
    return f.good();
}
