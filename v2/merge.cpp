// Merge shard counts with equal weight per byte within each source.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <string>
#include <vector>
using namespace std;
using Counts = unordered_map<string, double>;
void save(Counts& counts, const char* name, size_t limit) {
    vector<pair<int,string>> rows;
    for(const auto& [s,f]:counts) {
        if (f>=8 && s.find('@')==string::npos && s.find("://")==string::npos)
            rows.emplace_back(int(f+0.5),s);
    }
    cerr<<name<<" types "<<counts.size()<<" eligible "<<rows.size()<<endl;
    Counts().swap(counts);
    auto cmp=[](auto& a,auto& b){return a.first!=b.first ? a.first>b.first : a.second<b.second;};
    if(rows.size()>limit) {
        nth_element(rows.begin(), rows.begin()+limit, rows.end(), cmp);
        rows.resize(limit);
    }
    sort(rows.begin(), rows.end(), cmp);
    ofstream f(name,ios::binary);
    for(auto& [count,w]:rows) {
        f.put(w.size());
        f.write(w.data(),w.size());
        f.write((char*)&count,4);
    }
    if(!f.good()) throw runtime_error(name);
}
int main(){
    Counts singles, pairs;
    double weight;
    int stride;
    string file;
    while(cin>>file>>weight>>stride){
        ifstream input(file, ios::binary);
        for(auto table:{&singles,&pairs}) {
            int len;
            while((len=input.get())>0) {
                string w(len,0);
                uint32_t n;
                input.read(w.data(),len);
                input.read((char*)&n,4);
                (*table)[w]+=weight*n*(table==&pairs ? stride:1);
            }
            if(!input) throw runtime_error(file);
        }
        cerr<<file<<" "<<singles.size()<<" "<<pairs.size()<<endl;
    }
    save(pairs,"pairs.bin",150000);
    save(singles,"words.bin",2000000);
}
