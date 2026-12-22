#include <unordered_map>
#include <utility>
static std::unordered_map<U,std::vector<std::pair<size_t,U>>> anchor;
static unsigned char quick[1<<18];
static std::unordered_set<U> tiny;
static U ns=0,nt=0;
extern "C" void shortset(const U *p,size_t n){
 for(size_t j=0;j<n;j++,p+=3){
  anchor[*p].emplace_back(p[1],p[2]); quick[*p&262143]=1;
 }
}
extern "C" void tinyset(const U *p,size_t n){tiny.insert(p,p+n);}
extern "C" U shorts(){return ns;}
extern "C" U tinies(){return nt;}
template<class F> void shortscan(const uint32_t *p,size_t n,F hit){
 U base=1;
 for(int j=0;j<8;++j)base*=mul;
 U h=0;
 for(size_t j=0;j<n;j++){
  h=h*mul+p[j]+1;
  if(j>=8) h-=base*(p[j-8]+1);
  if(j<7 || !quick[h&262143]) continue;
  auto m=anchor.find(h);if(m==anchor.end()) continue;
  for(const auto& item:m->second){
   size_t end=j-7+item.first;
   if(end>n)continue;
   U k=h;
   for(size_t a=j+1;a<end;++a) k=k*mul+p[a]+1;
   if(k==item.second) hit(j-7,end);
  }
 }
}
static std::vector<U> table(1ULL<<26,0);
static constexpr U mask=(1ULL<<26)-1;
static bool zero=false;
static void insert32(U k){
 if(!k){zero=true;return;}
 U pos=k&mask;
 while(table[pos]&&table[pos]!=k)pos=(pos+1)&mask;
 table[pos]=k;
}
static bool hit32(U k){
 if(!k)return zero;
 U pos=k&mask;
 while(table[pos]!=0){if(table[pos]==k)return true;pos=(pos+1)&mask;}
 return false;
}
