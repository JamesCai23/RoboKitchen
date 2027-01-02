#include "parallel.h"
#include <memory>
#include <vector>
#include <immintrin.h>
#include <omp.h>
using namespace strands;
#include "host_projection.h"
#include "packed.h"
namespace {
// Keep the complete contact list. A worker reserves storage a tile at a
// time and visits only its own tiles until the next broad phase.
constexpr int workers=8, tile=256;
struct alignas(64) Partial {
    U weight[N];
    Displacement offset[N];
    std::vector<int> blocks,active;
    int size;
    std::vector<unsigned> potential;
    std::vector<Fixed4> fixed;
    // A node can receive impulses only from workers with an incident pair.
    // Build the transposed incidence mask once per discovery.
    unsigned char touches[N];
    bool escaped;
    void prepare(State &s){
        fixed.resize(size/4);active.reserve(size);
        for(int k=0;k<size/4;k++)
            fixed[k].prepare(&s.contact.pair[blocks[4*k/tile]+4*k%tile]);
    }
};
struct Host {
    State s;
    Partial partial[workers];
    unsigned char mask[N];
    // Record the range emitted by each 16-edge search group. The original
    // static interleave balances discovery. Assign projection in spatial
    // order after the actual number of pairs is known.
    struct Span {int begin,end,first;};
    Span range[(N+15)/16];
    void partition(int rank,int n){
        // Prefix only the 270 group lengths. Each producer copies its
        // own disjoint spans, without a serial permutation of every pair.
        #pragma omp single
        {
            int total=0;
            for(int k=0;k<edges;k+=16){
                auto& g=range[k/16];
                g.first=total;
                total+=g.end-g.begin;
            }
            s.pairs=total;
        }
        auto& mine=partial[rank];
        for(int k=rank*16;k<edges;k+=16*n){
            const auto& g=range[k/16];
            for(int r=g.begin;r<g.end;r++){
                int src=mine.blocks[r/tile]+r%tile,dst=g.first+(r-g.begin);
                s.contact.pair[dst]=staging[src];
                s.closed[dst]=closed[src];
            }
        }
        int lo=s.pairs*rank/n,hi=s.pairs*(rank+1)/n;
        mine.size=hi-lo;mine.blocks.clear();
        for(int a=lo;a<hi;a+=tile)mine.blocks.push_back(a);
        #pragma omp barrier
    }
    Pair staging[MAXPAIRS];
    unsigned char closed[MAXPAIRS];
    // The same per-rank set of incident nodes is read in every Jacobi
    // reduction. Leave each lane's writes private, and give its owner
    // exactly the same 13-node rows as in the beam pass.
    static int row_begin(int rank,int n){return rank*(N/K/n)+std::min(rank,N/K%n);}
    void map_nodes(int rank,int n){
        auto& mine=partial[rank];
        std::fill_n(mine.touches,N,0);
        for(int t=0;t<mine.size;t+=tile){
            int a=mine.blocks[t/tile];
            for(int j=a;j<a+min(tile,mine.size-t);j++){
                auto& p=s.contact.pair[j];
                mine.touches[p.i]=mine.touches[p.i+1]=1<<rank;
                mine.touches[p.j]=mine.touches[p.j+1]=1<<rank;
            }
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(int i=0;i<N;i++){
            unsigned char m=0;
            for(int j=0;j<n;j++)m|=partial[j].touches[i];
            mask[i]=m;
        }
    }
    static constexpr int edges=N/K*(K-1), bins=4096;
    // Packed in order of the bucket of the low X endpoint. The remaining
    // axis tests are sixteen signed short interval comparisons at once.
    alignas(64) short box[6][edges+16]{};
    int index[edges],start[bins+1],limit[edges],links[N],cursor;
    static int bucket(short x){return (int(x)+32768)>>4;}
    void packBounds(bool refresh){
        std::fill_n(start,bins+1,0);
        int total=0;
        for(int i=0;i<N;i++){
            if(links[i]<0){s.d.error=3;return;}
            if(!links[i])continue;
            total+=links[i];
            start[bucket(s.extent[i].lx)+1]++;
        }
        if(total>(refresh?State::storage:H)){s.d.error=1;return;}
        for(int i=1;i<=bins;i++)start[i]+=start[i-1];
        for(int i=0;i<N;i++)if(links[i]){
            auto a=s.extent[i];int j=start[bucket(a.lx)]++;
            index[j]=i;
            box[0][j]=a.lx;box[1][j]=a.ly;box[2][j]=a.lz;
            box[3][j]=a.hx;box[4][j]=a.hy;box[5][j]=a.hz;
        }
        for(int i=0;i<edges;i++)limit[i]=start[bucket(box[3][i])];
        cursor=0;
    }
    void search(Partial& mine,int k,bool refresh){
        int i=index[k];
        auto a=s.extent[i];
        auto v0=_mm256_set1_epi16(a.hx),v1=_mm256_set1_epi16(a.hy),v2=_mm256_set1_epi16(a.hz);
        auto v3=_mm256_set1_epi16(a.lx),v4=_mm256_set1_epi16(a.ly),v5=_mm256_set1_epi16(a.lz);
        int neighbors[4],count=0;
        for(int j=k+1;j<limit[k];j+=16){
            auto load=[&](int row){return _mm256_loadu_si256((const __m256i*)(box[row]+j));};
            auto x=_mm256_cmpgt_epi16(load(0),v0)|_mm256_cmpgt_epi16(v3,load(3));
            auto y=_mm256_cmpgt_epi16(load(1),v1)|_mm256_cmpgt_epi16(v4,load(4));
            auto z=_mm256_cmpgt_epi16(load(2),v2)|_mm256_cmpgt_epi16(v5,load(5));
            unsigned keep=~unsigned(_mm256_movemask_epi8(x|y|z))&0x55555555u;
            while(keep){
                int id=j+__builtin_ctz(keep)/2;
                if(id>=limit[k])break;
                keep&=keep-1;
                int m=index[id];if(abs(i-m)<=2 && i/K==m/K)continue;
                if(refresh)mine.potential.push_back(unsigned(i)<<16|unsigned(m));
                neighbors[count++]=m;
                if(count==4){
                    Pair p[4];bool hit[4];
                    unsigned live=closest4(s,i,neighbors,p,hit,refresh);
                    for(;live;live&=live-1){
                        int lane=__builtin_ctz(live);add(mine,p[lane],hit[lane]);
                    }
                    count=0;
                }
            }
        }
        for(int j=0;j<count;j++){
            Pair p;bool touching;
            if(s.narrow(i,neighbors[j],refresh,p,touching))add(mine,p,touching);
        }
    }
    void project(double h,int refine,int rank,int n,bool justFound=false,bool chain=false){
        Partial &mine=partial[rank];

        auto &active=mine.active;
        active.clear();
        for(int t=0;t<mine.size;t+=tile){
            int first=mine.blocks[t/tile],end=first+min(tile,mine.size-t);
            if(!refine){
                auto fixed=mine.fixed.data()+t/4;
                for(;first+4<=end;first+=4)(fixed++)->project(s,first,mine.weight,active);
            }
            if(refine && !justFound)for(;first+4<=end;first+=4)pressure4(s,first,refine,mine.weight,active);
            for(int i=first;i<end;i++)
                if(s.propose(i,refine,mine.weight,justFound))active.push_back(i);
        }
        #pragma omp barrier
        int low=K*row_begin(rank,n),high=K*row_begin(rank+1,n);
        for(int i=low;i<high;i++){
            U w=0;
            for(unsigned m=mask[i];m;m&=m-1){
                auto &value=partial[__builtin_ctz(m)].weight[i];
                w+=value;value=0;
            }
            s.weight[i]=w;
        }
        #pragma omp barrier
        for(int i:active)distribute(s,i,mine.offset);
        #pragma omp barrier
        for(int i=low;i<high;i++){
            Displacement total{};
            for(unsigned m=mask[i];m;m&=m-1){
                auto &v=partial[__builtin_ctz(m)].offset[i];
                total.xyz=_mm256_add_epi64(total.xyz,v.xyz);v=Displacement{};
            }
            s.offset[i]=total.sum();
            s.boundaries(i,h);
        }
        // No inter-beam reads until the next pair pass. The caller joins
        // explicitly before any stage whose ownership differs.
        if(!chain){
            #pragma omp barrier
        }
    }
    void add(Partial& mine,Pair p,bool touching){
        if(!(mine.size%tile)){
            int start=__atomic_fetch_add(&cursor,tile,__ATOMIC_RELAXED);
            // At most one partial tile per worker. Recover the final slots
            // from padding by compacting on dense overflow (see find).
            if(start>=MAXPAIRS){__atomic_store_n(&s.d.error,2,__ATOMIC_RELAXED);return;}
            mine.blocks.push_back(start);
        }
        int row=mine.blocks.back()+mine.size++%tile;
        staging[row]=p;closed[row]=touching;
    }
    void revisit(Partial& mine){
        int last=-1,neighbors[4],count=0;
        auto tail=[&](){
            for(int l=0;l<count;l++){
                Pair p;bool hit;
                if(s.narrow(last,neighbors[l],true,p,hit))add(mine,p,hit);
            }
            count=0;
        };
        for(unsigned pair:mine.potential){
            int i=pair>>16,j=pair&65535;
            if(!s.extent[i].overlaps(s.extent[j]))continue;
            if(i!=last){tail();last=i;}
            neighbors[count++]=j;
            if(count==4){
                Pair p[4];bool hit[4];
                for(unsigned m=closest4(s,i,neighbors,p,hit,true);m;m&=m-1){
                    int l=__builtin_ctz(m);add(mine,p[l],hit[l]);
                }
                count=0;
            }
        }
        tail();
    }
    void find(bool refresh,int pass=0){
        Partial& mine=partial[omp_get_thread_num()];
        mine.size=0;mine.blocks.clear();
        if(pass){
            bool escaped=false;
            #pragma omp for schedule(static) nowait
            for(int i=0;i<N;i++)escaped|=s.escaped(i);
            mine.escaped=escaped;
            #pragma omp barrier
            #pragma omp single
            {
                s.rebuild=0;
                for(int i=0;i<omp_get_num_threads();i++)s.rebuild|=partial[i].escaped;
            }
        }
        bool rebuild=!pass || s.rebuild;
        #pragma omp for schedule(static)
        for(int i=0;i<N;i++){
            Cell lo,hi;
            links[i]=s.bounds(i,!refresh,lo,hi,refresh&&rebuild);
        }
        if(rebuild){
            mine.potential.clear();
            #pragma omp single
            packBounds(refresh);
            if(s.d.error)return;
            #pragma omp barrier
            #pragma omp for schedule(static,1)
            for(int k=0;k<edges;k+=16){
                auto &block=range[k/16];block.begin=mine.size;
                for(int j=k;j<min(edges,k+16);j++)search(mine,j,refresh);
                block.end=mine.size;
            }
        }else{
            #pragma omp single
            cursor=0;
            revisit(mine);
            #pragma omp barrier
        }
        bool dense=s.d.error==2;
        #pragma omp barrier
        if(dense){
            // Rebuild in the original contiguous layout if the last few
            // partially filled tiles reach capacity. Never cull a contact.
            #pragma omp single
            {
                s.d.error=0;s.pairs=s.links=s.allocated=0;
                std::fill_n(s.heads,H,0);
                for(int i=0;i<N;i++)s.insert(i,!refresh);
                for(int i=0;i<H;i++)s.reserve_bin(i);
                for(int i=0;i<s.links;i++)s.pack(i);
            }
            #pragma omp for schedule(static,64)
            for(int i=0;i<s.links;i++)s.discover(i,refresh);
            mine.size=0;mine.blocks.clear();
            for(int i=omp_get_thread_num()*tile;i<s.pairs;i+=omp_get_num_threads()*tile){
                mine.blocks.push_back(i);mine.size+=min(tile,s.pairs-i);
            }
        }else{
            if(rebuild)partition(omp_get_thread_num(),omp_get_num_threads());
            else {
                for(int t=0;t<mine.size;t+=tile){
                    int a=mine.blocks[t/tile];
                    for(int i=a;i<a+min(tile,mine.size-t);i++){
                        s.contact.pair[i]=staging[i];s.closed[i]=closed[i];
                    }
                }
                #pragma omp single
                s.pairs=cursor;
            }
        }
    }
    void advance(double dt,int pieces,int passes){
        int rank=omp_get_thread_num(),n=omp_get_num_threads();
        double h=dt/pieces;
        std::fill_n(partial[rank].weight,N,0);
        std::fill_n(partial[rank].offset,N,Displacement{});
        #pragma omp for schedule(static)
        for(int i=0;i<N;i++)s.init(i);
        for(int sub=0;sub<pieces;sub++){
            #pragma omp for schedule(static)
            for(int i=0;i<N;i++)s.advance(i,h);
            find(false);
            if(!s.d.error){
                partial[rank].prepare(s);
                map_nodes(rank,n);
            }
            if(s.d.error)return;
            for(int it=0;it<passes;it++){
                for(int i=row_begin(rank,n);i<row_begin(rank+1,n);i++)s.sweep(i,it,sub,pieces,h,passes);
                #pragma omp barrier
                const int repeats=pieces==4?2:1;
                for(int sweep=0;sweep<repeats;sweep++)
                    project(h,0,rank,n,false,sweep+1==repeats && it+1<passes);
                if(s.d.count && it+1==passes){
                    #pragma omp for schedule(static)
                    for(int i=0;i<s.d.count;i++)s.fork(i,sub,pieces,h,it,passes);
                }
            }
            #pragma omp for schedule(static)
            for(int i=0;i<N;i++)s.rim(i,h);
            if(sub==pieces-1){
                for(int pass=0;pass<REFRESH;pass++){
                    find(true,pass);
                    if(s.d.error)return;
                    map_nodes(rank,n);
                    for(int j=0;j<RELINEARIZE;j++)project(h,pass+1==REFRESH?2:1,rank,n,j==0);
                }
            }
            #pragma omp for schedule(static)
            for(int i=0;i<N;i++)s.finish(i,h);
            #pragma omp for schedule(static)
            for(int i=0;i<N/K;i++)s.relax(i);
        }
    }
};
}
extern "C" int host_solve(Data *data,double dt,int pieces,int passes){
    static thread_local std::unique_ptr<Host> storage(new Host);
    Host &host=*storage;
    host.s.d=*data;
    #pragma omp parallel num_threads(workers)
    host.advance(dt,pieces,passes);
    if(host.s.d.error)return host.s.d.error;
    for(int i=0;i<N;i++)host.s.report(i);
    *data=host.s.d;
    return 0;
}
