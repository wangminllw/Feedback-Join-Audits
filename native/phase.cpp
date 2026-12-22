// Minimax width of a single sorted bucket at every integer budget.
// Inputs are nonnegative 32-bit sequences in the benchmark ranges.
// Costs are nonnegative for the dense scan and strictly positive for the band.
#include <vector>
#include <algorithm>
#include <cstdint>
#include <limits>
using I=std::int64_t;
constexpr I INF=std::numeric_limits<I>::max()/4;
using std::min;
using std::max;

template<bool Band> static void compute(int n,int cap,const int* a,const int* b,
                                       const int* cost,I* answer){
    const int width=cap+1;
    const int max_index=Band?min(n,cap):n/2;
    const int rows=max_index+1;
    std::vector<I> table(4*rows*width,INF);
    I* L=table.data();
    I* R=L+rows*width;
    I* X=R+rows*width;
    I* Y=X+rows*width;
    L[0]=0;
    auto update=[&](I* dst,const I* src,I delta,int fee){
        for(int c=0;c<=cap-fee;++c){
            if(src[c]!=INF)dst[c+fee]=min(dst[c+fee],src[c]+delta);
        }
    };
    for(int i=0;i<n;++i){
        const int r=n-i;
        std::fill(X,X+rows*width,INF);
        std::fill(Y,Y+rows*width,INF);
        for(int j=0;j<=max_index;++j){
            int h=Band?i-j:j;
            if(h<0 || h>i || h>r || h>n/2)continue;
            I* from=L+j*width;
            auto push=[&](I* dst,int k,I delta,int fee){
                if(k>=0 && k<=max_index)update(dst+k*width,from,delta,fee);
            };
            push(R,Band?r-h:h,0,0); // switch at a gap
            if(h<r){
                push(X,Band?j+1:h,0,cost[i]);
                push(Y,Band?r-1-h:h,0,0); // retain a median
            }
            if(h+1<r && h<n/2)push(X,Band?j:h+1,-I(a[i])*(b[n-1-h]-b[h]),0);
        }
        for(int j=0;j<=max_index;++j){
            int h=Band?r-j:j;
            if(h<0 || h>i || h>r || h>n/2)continue;
            I* from=R+j*width;
            if(h<r)update(Y+(Band?j-1:h)*width,from,0,cost[i]);
            if(h>0)update(Y+(Band?j:h-1)*width,from,I(a[i])*(b[n-h]-b[h-1]),0);
        }
        std::swap(L,X);std::swap(R,Y);
    }
    I best=INF;
    for(int c=0;c<=cap;++c){
        best=min(best,R[c]);
        if(!Band || n<=max_index)best=min(best,L[(Band?n:0)*width+c]);
        answer[c]=best;
    }
}
extern "C" int widths(int band,int n,int cap,const int* a,const int* b,
                      const int* fees,I* answer){
    if(n<=0 || n>2000000 || cap<0 || cap>1000000)return 1;
    if(I(cap+1)*(band?min(n,cap)+1:n/2+1)>16000000)return 2;
    for(int i=0;i<n;++i){
        if(a[i]<0 || a[i]>1000000 || b[i]<0 || b[i]>1000000 ||
           fees[i]<(band?1:0) || (i && (a[i]<a[i-1] || b[i]<b[i-1])))return 3;
    }
    try{
        if(band)compute<true>(n,cap,a,b,fees,answer);
        else compute<false>(n,cap,a,b,fees,answer);
    }catch(...){return 4;}
    return 0;
}
