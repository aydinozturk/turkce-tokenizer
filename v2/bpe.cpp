// Frequency-weighted byte pair merges. No initial vocabulary besides 256 bytes.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Key = uint64_t;
using Weight = int64_t;
struct Word {vector<int> ids; int freq;};
struct Pair {Weight freq=0; vector<int> postings;};
Key key(int a, int b) {return (Key(a)<<32) | uint32_t(b);}

int main(){
    vector<string> tokens;
    unordered_map<string,int> ids;
    for(int i=0;i<256;++i) {
        tokens.emplace_back(1,char(i));
        ids[tokens.back()] = i;
    }
    ifstream f("words.bin", ios::binary);
    vector<Word> words;
    unordered_map<Key,Pair> pairs;
    int n;
    while((n=f.get())>0) {
        Word word;
        word.ids.reserve(n);
        for(int i=0;i<n;++i) word.ids.push_back(f.get());
        f.read((char*)&word.freq,4);
        for(int i=1;i<n;++i){
            auto& rec=pairs[key(word.ids[i-1],word.ids[i])];
            rec.freq+=word.freq;
            rec.postings.push_back(words.size());
        }
        words.push_back(move(word));
    }
    if(words.empty()) return 1;
    priority_queue<pair<Weight,Key>> q;
    for(auto& [k,r]:pairs) q.emplace(r.freq,k);
    vector<int> newids;
    vector<Key> changed;
    vector<bool> joined;
    while(tokens.size()<165000 && !q.empty()){
        auto [weight,k]=q.top(); q.pop();
        auto& rec=pairs.at(k);
        if(rec.freq!=weight || !weight) continue;
        int a=k>>32,b=uint32_t(k);
        string term=tokens[a]+tokens[b];
        auto [it,added]=ids.emplace(term, tokens.size());
        int id=it->second;
        if(added) tokens.push_back(term);
        auto postings=move(rec.postings);
        changed.clear();
        for(int index:postings){
            auto& word=words[index];
            auto& v=word.ids;
            bool found=false;
            for(int j=1;j<(int)v.size();++j)
                if(v[j-1]==a && v[j]==b){found=true;break;}
            if(!found) continue;
            newids.clear();
            joined.clear();
            for(int j=0;j<(int)v.size();++j){
                if(v[j]==a && j+1<(int)v.size() && v[j+1]==b) {
                    // Remove the internal edge and any edge touching a merge.
                    if(j && !joined.back()) {
                        Key old=key(v[j-1],a);
                        pairs[old].freq-=word.freq;
                        changed.push_back(old);
                    }
                    pairs[k].freq-=word.freq;
                    if(j+2<(int)v.size()){
                        Key old=key(b,v[j+2]);
                        pairs[old].freq-=word.freq;
                        changed.push_back(old);
                    }
                    newids.push_back(id);
                    joined.push_back(true);
                    ++j;
                } else {newids.push_back(v[j]); joined.push_back(false);}
            }
            for(int j=1;j<(int)newids.size();++j){
                if(!joined[j] && !joined[j-1]) continue;
                Key next=key(newids[j-1],newids[j]);
                auto& r=pairs[next];
                r.freq+=word.freq;
                r.postings.push_back(index);
                changed.push_back(next);
            }
            v.assign(newids.begin(),newids.end());
        }
        if(pairs[k].freq!=0) throw logic_error("incorrect pair count");
        sort(changed.begin(),changed.end());
        changed.erase(unique(changed.begin(),changed.end()),changed.end());
        for(auto c:changed){
            auto freq=pairs[c].freq;
            if(freq<0) throw logic_error("negative pair count");
            if(freq) q.emplace(freq,c);
        }
        if(tokens.size()%10000==0) cerr<<tokens.size()<<" "<<weight<<endl;
    }
    ofstream out("candidates.bin",ios::binary);
    for(const auto& t:tokens){
        out.put(t.size());
        out.write(t.data(),t.size());
    }
    cerr<<"candidates "<<tokens.size()<<endl;
}
