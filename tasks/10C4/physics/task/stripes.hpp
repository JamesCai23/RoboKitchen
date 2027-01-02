// Multi-colour Gauss-Seidel over the eight predictor buckets of every node.
// A query occupies x bins [u,u+1]. Like-parity strips are disjoint, so
// all eight buckets and both moving endpoints belong to the same worker.
// Within a strip, use the original order, including reverse strand insertion.
// Resolve each actual pair from current doubles, not the predicted distance.
#include <atomic>
#include <array>
#include <immintrin.h>
struct Stripes {
 using Id=unsigned short;
 // Periodic indexing is acceleration only. Aliases increase candidate counts,
 // never identify two nodes, and the exact world-space sphere test follows.
 static constexpr int SX=64, SY=32,SZ=32, NB=SX*SY*SZ;
 static inline unsigned hashcell(int x,int y,int z){
    return ((unsigned(x)&(SX-1))<<10)|((unsigned(y)&(SY-1))<<5)|(unsigned(z)&(SZ-1));
 }
 struct Row {Id h[8],size[8];unsigned own;};
 struct Bin {unsigned start,used;};
 struct List {vector<Id> ids;unsigned weight=0;};
 vector<Row> rows;
 vector<Bin> bins;
 vector<unsigned> occupied;
 vector<Id> members;
 vector<unsigned> xyz;
 // Project coordinates onto a periodic 1/8192 m lattice for rejection
 // only. Modular distance can only *shorten* the coordinate difference.
 // Each rounded separation differs by at most one unit per axis, so
 // sqrt(3) extra units cover all rounding at every coordinate boundary.
 __attribute__((target("avx2"))) static inline unsigned pack(V p){
   unsigned x=_mm_cvtsd_si32(_mm_set_sd(p.x*8192));
   unsigned y=_mm_cvtsd_si32(_mm_set_sd(p.y*8192));
   unsigned z=_mm_cvtsd_si32(_mm_set_sd(p.z*8192));
   return (x&255)|((y&255)<<8)|((z&255)<<16);
 }
 __attribute__((target("avx2"))) inline unsigned near8(int pos,unsigned center,__m256i limit){
   __m256i d=_mm256_sub_epi8(_mm256_loadu_si256((const __m256i*)(xyz.data()+pos)),_mm256_set1_epi32(center));
   d=_mm256_min_epu8(_mm256_abs_epi8(d),_mm256_set1_epi8(127));
   __m256i squares=_mm256_maddubs_epi16(d,d);
   __m256i sum=_mm256_madd_epi16(squares,_mm256_set1_epi16(1));
   return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(limit,sum)));
 }
 List strip[SX*SY];
 vector<int> jobs[4];
 template<class Test>
 __attribute__((target("avx2"))) void visit(Team<6>& team,int n,V* x,double step,Test test){
   int count=n*N;
   rows.resize(count);bins.resize(NB);
   occupied.clear();
   for(auto& set:jobs)set.clear();
   for(int k=0;k<n;k++){
     for(int i=k*N;i<(k+1)*N;++i){
       V p=x[i]*step;
       int a=floor(p.x),b=floor(p.y),c=floor(p.z);
       int da=(p.x-a>.5?1:-1),db=(p.y-b>.5?1:-1),dc=(p.z-c>.5?1:-1);
       auto& r=rows[i];
       r.h[0]=hashcell(a,b,c);r.h[1]=hashcell(a,b,c+dc);
       r.h[2]=hashcell(a,b+db,c);r.h[3]=hashcell(a,b+db,c+dc);
       r.h[4]=hashcell(a+da,b,c);r.h[5]=hashcell(a+da,b,c+dc);
       r.h[6]=hashcell(a+da,b+db,c);r.h[7]=hashcell(a+da,b+db,c+dc);
       int sx=min(a,a+da)&(SX-1),sy=min(b,b+db)&(SY-1);
       int s=sy*SX+sx;
       unsigned cost=0;
       for(int j=0;j<8;++j){r.size[j]=bins[r.h[j]].used;cost+=r.size[j];}
       if(cost){
         List& list=strip[s];
         if(list.ids.empty())jobs[(sx&1)+2*(sy&1)].push_back(s);
         list.ids.push_back(i);list.weight+=cost+9;
       }
     }
     for(int i=k*N;i<(k+1)*N;++i){
       unsigned id=rows[i].h[0];
       if(!bins[id].used++)occupied.push_back(id);
     }
   }
   int end=0;
   for(auto key:occupied){auto& h=bins[key];end+=h.used;h.start=end;end+=7;h.used=0;}

   members.resize(end);xyz.resize(end);
   for(int i=0;i<count;i++){
     auto& h=bins[rows[i].h[0]];int slot=h.start-++h.used;
     rows[i].own=slot;members[slot]=i;xyz[slot]=pack(x[i]);
   }
   int padded=ceil(4096./step)+2;
   __m256i limit=_mm256_set1_epi32(padded*padded);
   struct alignas(64) Sync {
     atomic<int> cursor{0},done{0};
   } phase[4];
   for(auto& set:jobs)
     sort(set.begin(),set.end(),[&](int a,int b){return strip[a].weight>strip[b].weight;});
   team.run([&](int lane) __attribute__((target("avx2"))) {
     for(int index=0;index<4;++index){
        auto &set=jobs[index];auto &barrier=phase[index];
        auto &cursor=barrier.cursor;
        for(;;){
          int s=cursor.fetch_add(1,memory_order_relaxed);
          if(s>=int(set.size()))break;
          auto &list=strip[set[s]];
          for(int i:list.ids){
             auto &r=rows[i]; V point=x[i];unsigned code=xyz[r.own];
             for(int j=0;j<8;++j){
                if(!r.size[j])continue;
                int last=bins[r.h[j]].start,pos=last-r.size[j];
                while(pos<last){
                   unsigned mask=near8(pos,code,limit);
                   int m=mask?__builtin_ctz(mask):8;
                   pos+=m;
                   if(pos>=last)break;
                   if(m==8)continue;
                   const int other=members[pos];
                   test(i,other,point);
                   xyz[pos]=pack(x[other]);code=pack(point);++pos;
                }
             }
             x[i]=point;
             xyz[r.own]=code;
          }
          list.ids.clear();list.weight=0;
        }
        if(index!=3 && barrier.done.fetch_add(1,memory_order_acq_rel)+1<Team<6>::size){
           int spins=0;
           while(barrier.done.load(memory_order_acquire)<Team<6>::size){
               _mm_pause();
               if(++spins==256){spins=0;this_thread::yield();}
           }
        }
     }
   });
   for(unsigned id:occupied)bins[id]={};
 }
};
