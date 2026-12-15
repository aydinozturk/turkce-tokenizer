// Lexicographic index of training windows. No inference document is indexed.
#include <algorithm>
#include <numeric>
#include <cstdint>
using U=uint16_t;
constexpr int K=9;
extern "C" void build(const U* data,int n,int* order){
    std::iota(order,order+n,0);
    std::sort(order,order+n,[&](int l,int r){
        int i=0;
        for(;i<K && l+i<n && r+i<n;i++)
            if(data[l+i]!=data[r+i])return data[l+i]<data[r+i];
        return i<K && l>r;
    });
}
struct Range{int lo,hi;};
static Range narrow(const U* d,int n,const int* idx,Range r,int col,int value){
    auto lower=[&](int v){
        int a=r.lo,b=r.hi;
        while(a<b){
            int mid=(a+b)/2,j=idx[mid]+col;
            if(j>=n || d[j]<v)a=mid+1;
            else b=mid;
        }
        return a;
    };
    return {lower(value),lower(value+1)};
}
static Range context(const U* d,int n,const int* idx,const U* prefix,int len){
    Range r{0,n};
    for(int j=0;j<len;j++){
        r=narrow(d,n,idx,r,j,prefix[j]);
        if(r.hi==r.lo)break;
    }
    if(r.lo<r.hi && idx[r.lo]+len==n)r.lo++;
    return r;
}
extern "C" void stats(const U* d,int n,const int* idx,const U* query,int m,int* out){
    for(int i=1;i<m;i++)for(int k=1;k<K && k<=i;k++){
        Range r=context(d,n,idx,query+i-k,k);
        if(r.lo==r.hi)break;
        Range q=narrow(d,n,idx,r,k,query[i]);
        int j=((i-1)*(K-1)+k-1)*2;
        out[j]=r.hi-r.lo;
        out[j+1]=q.hi-q.lo;
    }
}
extern "C" void hist(const U* d,int n,const int* idx,const U* prefix,int len,int* out,int vocab){
    for(int k=1;k<K && k<=len;k++){
        Range r=context(d,n,idx,prefix+len-k,k);
        if(r.lo==r.hi)break;
        for(int j=r.lo;j<r.hi;j++)out[(k-1)*vocab+d[idx[j]+k]]++;
    }
}
