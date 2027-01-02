// Host form of packing.cu's 64x32x32 checkerboard. Each cell owns just
// the pairs for which it is the lower corner. All coordinates are double.
#include <omp.h>
#include <cstdint>
namespace contact {
constexpr int M=64*32*32, team=6;
inline int key(int x,int y,int z){return (x&63)|((y&31)<<6)|((z&31)<<11);}
inline int phase(int k){return (k&1)|((k>>5)&2)|((k>>9)&4);}
struct alignas(64) Node {
    V p,prev;
    double r;
    int id,rod;
};
struct Edge {uint16_t i,j;};
// Neighbours owned by equal checkerboard parity are disjoint. Store
// several consecutive owners together so the five passes stream through
// one array, without a separate allocation/indirection per owner.
struct alignas(64) Tile {
    static constexpr int width=6;
    int k[width];
    vector<Edge> pairs;
    int used,n;
};
struct Grid {
    struct Span {uint16_t start,size;};
    Span cells[M];
    int next[9716],head[M],offset[9716],cell[9716];
    uint8_t occupied[M];
    uint64_t populated[M/64];
    Node nodes[9716];
    vector<Tile> jobs[8];
    int count[8],split[8][team+1];
    void partition(int n,const int* loc){
        fill_n(head,M,-1);
        fill_n(occupied,M,0);
        fill_n(populated,M/64,0);
        fill_n(count,8,0);
        for(int i=0;i<n;i++)if(loc[i]>=0){
            int k=cell[i];
            // Ascending insert at head produces descending node IDs.
            next[i]=head[k];head[k]=i;
            if(next[i]>=0)continue;
            uint64_t x=uint64_t(1)<<(k&63);
            uint64_t owners=x|(x>>1)|(x<<63);
            for(int yz=0;yz<4;yz++){
                int y=((k>>6)-(yz&1))&31,z=((k>>11)-(yz>>1))&31;
                int row=y+32*z;
                populated[row]|=owners;
                occupied[64*row+(k&63)]|=1<<(2*yz);
                occupied[64*row+((k-1)&63)]|=2<<(2*yz);
            }
        }
        // Spatially adjacent jobs stay adjacent across phases. A cache line
        // belongs to one node, so disjoint tiles never invalidate each other.
        int out=0;
        for(int row=0;row<M/64;row++)
        for(uint64_t mask=populated[row];mask;mask&=mask-1){
            int k=64*row+__builtin_ctzll(mask);
            int bits=occupied[k];
            const int start=out;
            for(int i=head[k];i>=0;i=next[i])offset[i]=out++;
            cells[k]={uint16_t(start),uint16_t(out-start)};
            // An owning pair has no shared set bit in the corner IDs.
            if((bits&1)||((bits&2)&&(bits&84))||((bits&4)&&(bits&48))||((bits&8)&&(bits&16))){
                int ph=phase(k),j=count[ph]-1;
                if(j<0||jobs[ph][j].n==Tile::width){
                    j=count[ph]++;
                    if(j==int(jobs[ph].size()))jobs[ph].emplace_back();
                    jobs[ph][j].n=0;
                }
                auto& tile=jobs[ph][j];
                tile.k[tile.n++]=k;
            }
        }
    }
    void candidates(Tile& job)const{
        auto& pairs=job.pairs;
        int used=0;
        for(int slot=0;slot<job.n;++slot){
            const int k=job.k[slot];
            Span spans[8]={};
            for(int c=0;c<8;++c)if(occupied[k]&(1<<c))
                spans[c]=cells[key(k+(c&1),(k>>6)+((c>>1)&1),(k>>11)+(c>>2))];
            // Lower-corner ownership in the same mask/warp order as packing.cu.
            // A span is already contiguous, sorted high-to-low by original ID.
            static constexpr int corners[][2]={
                {0,0},{0,1},{0,2},{0,3},{2,1},{0,4},{0,5},{4,1},
                {0,6},{4,2},{0,7},{2,5},{4,3},{6,1}};
            for(auto &pair:corners){
                Span a=spans[pair[0]],b=spans[pair[1]];
                if(!a.size||!b.size)continue;
                if(a.size>b.size)swap(a,b);
                int na=a.size,nb=b.size;
                const bool same=pair[0]==pair[1];
                // Grow once per span pair, not once per diagonal.
                if(used+na*nb>int(pairs.size()))pairs.resize(max(128,2*(used+na*nb)));
                for(int d=0;d<nb;d++){
                    // Two contiguous ranges, wrapping once per diagonal.
                    auto keep=[&](int u,int v){
                        int i=a.start+u,j=b.start+v;
                        pairs[used]={uint16_t(i),uint16_t(j)};
                        used+=(nodes[i].rod!=nodes[j].rod)&((nodes[i].p-nodes[j].p).l2()<.0104*.0104);
                    };
                    if(same){
                        for(int u=0;2*u<d;u++)keep(u,d-u);
                        for(int u=d+1;2*u<d+nb;u++)keep(u,d+nb-u);
                    }else{
                        int u=0;
                        for(;u<min(na,nb-d);u++)keep(u,u+d);
                        for(;u<na;u++)keep(u,u+d-nb);
                    }
                }
            }
        }
        job.used=used;
    }
    // Pay for balancing once per substep, not with an atomic ticket for
    // every handful of tiles during all forty phase barriers.
    void balance(int ph,int nt){
        int total=0;
        int nonempty=0;
        for(int j=0;j<count[ph];j++)if(jobs[ph][j].used){
            total+=jobs[ph][j].used+2;
            if(j!=nonempty)swap(jobs[ph][j],jobs[ph][nonempty]);
            ++nonempty;
        }
        count[ph]=nonempty;
        int start=0,n=0;
        for(int t=0;t<nt;t++){
            split[ph][t]=start;
            int bound=total*(t+1)/nt;
            while(start<count[ph]&&n<bound)n+=jobs[ph][start++].used+2;
        }
        split[ph][nt]=count[ph];
    }
};
}
