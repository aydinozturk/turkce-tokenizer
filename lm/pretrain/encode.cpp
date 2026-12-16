// Byte trie, same lexicographic DP and morphology tie-breaks as Orgu88V2.
#include <vector>
#include <tuple>
#include <algorithm>
using namespace std;
struct Node {
    int child[256]={}, id=-1, penalty=0, root=0;
};
static vector<Node> trie(1);
extern "C" void add(const unsigned char *s,int n,int id,int p,int r) {
    int v=0;
    for(int i=0;i<n;i++){
        int w=trie[v].child[s[i]];
        if(!w){
            w=trie.size();
            trie[v].child[s[i]]=w;
            trie.emplace_back();
        }
        v=w;
    }
    trie[v].id=id; trie[v].penalty=p; trie[v].root=r;
}
extern "C" int encode(const unsigned char *s,int n,int *out) {
    using State=tuple<int,int,int,int>;
    vector<State> dp(n+1,State{n+1,0,0,0});
    dp[0]={0,0,0,0};
    for(int i=0;i<n;i++){
        int v=0;
        bool boundary=!i || s[i]==32 || s[i-1]<=32;
        for(int j=i;j<n;j++){
            v=trie[v].child[s[j]];
            if(!v) break;
            const Node &t=trie[v];
            if(t.id>=0)
                dp[j+1]=min(dp[j+1],State{get<0>(dp[i])+1,get<1>(dp[i])+t.penalty-20*(boundary && t.root),t.id,i});
        }
    }
    int k=0;
    out[k++]=87997;
    for(int i=n;i;i=get<3>(dp[i])) out[k++]=get<2>(dp[i]);
    reverse(out+1,out+k);
    out[k++]=87998;
    return k;
}
