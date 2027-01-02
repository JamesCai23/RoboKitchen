// A bin is traversed from most recently inserted material to oldest.
// Contiguous float coordinates reject distant candidates, never solve forces.
// Every accepted pair still takes the original double precision response.
// Revisit the remainder of a vector whenever a correction moves either endpoint.
#include <immintrin.h>
struct VectorVisits {
 struct Row {unsigned short keys[8];};
 struct Bin {unsigned short begin,end;};
 vector<Row> rows;
 vector<Bin> bins;
 vector<unsigned short> members,occupied;
 vector<float> px,py,pz;
 static inline __attribute__((target("avx2"))) unsigned near8(const float* a,const float* b,const float* c,V p,__m256 bound){
   auto x=_mm256_sub_ps(_mm256_loadu_ps(a),_mm256_set1_ps(p.x));
   auto y=_mm256_sub_ps(_mm256_loadu_ps(b),_mm256_set1_ps(p.y));
   auto z=_mm256_sub_ps(_mm256_loadu_ps(c),_mm256_set1_ps(p.z));
   auto q=_mm256_add_ps(_mm256_mul_ps(x,x),_mm256_add_ps(_mm256_mul_ps(y,y),_mm256_mul_ps(z,z)));
   return _mm256_movemask_ps(_mm256_cmp_ps(q,bound,_CMP_LT_OQ));
 }
 template<class Sep,class Test>
 __attribute__((target("avx2"))) void visit(V* x,double step,const vector<int>& strands,Sep diameter,Test test){
   rows.resize(strands.size()*N);
   members.resize(rows.size()+8);
   px.resize(rows.size()+8);py.resize(rows.size()+8);pz.resize(rows.size()+8);
   bins.resize(H);occupied.clear();unsigned slot=0;
   for(int k:strands)for(int i=k*N;i<k*N+N;i++){
     V p=x[i]*step;
     int a=floor(p.x),b=floor(p.y),c=floor(p.z);
     int da=p.x-a>.5?1:-1,db=p.y-b>.5?1:-1,dc=p.z-c>.5?1:-1;
     auto* h=rows[slot++].keys;
     h[0]=key(a,b,c);h[1]=key(a,b,c+dc);
     h[2]=key(a,b+db,c);h[3]=key(a,b+db,c+dc);
     h[4]=key(a+da,b,c);h[5]=key(a+da,b,c+dc);
     h[6]=key(a+da,b+db,c);h[7]=key(a+da,b+db,c+dc);
     if(!bins[h[0]].end++)occupied.push_back(h[0]);
   }
   unsigned end=0;
   for(int id:occupied){auto& b=bins[id];end+=b.end;b.begin=b.end=end;}
   slot=0;
   for(int k:strands){
     const double sep=diameter(k);
     // All EN26 nodes lie inside +/- 5 m; even at +/-16 m the worst
     // float conversion error is <2 um per axis. Add 12 um clearance.
     const float padded=sep+.000012f;
     const __m256 bound=_mm256_set1_ps(padded*padded);
     for(int i=k*N;i<k*N+N;i++){
       auto& row=rows[slot++];
       V point=x[i];
       for(auto id:row.keys){
         Bin b=bins[id];
         // Fast path for short buckets mirrors the first eight entries
         // of the reverse traversal. Dead tail lanes are never admitted.
         int pos=b.begin,end=b.end;
         if(pos==end)continue;
         for(;;){
            unsigned hits=near8(px.data()+pos,py.data()+pos,pz.data()+pos,point,bound);
            unsigned delta=hits?__builtin_ctz(hits):8;
            pos+=delta;
            if(pos>=end)break;
            if(delta==8)continue;
            int j=members[pos];
            test(i,j,point,sep);
            px[pos]=x[j].x;py[pos]=x[j].y;pz[pos]=x[j].z;
            if(++pos==end)break;
         }
       }
       x[i]=point;
     }
     for(int j=0;j<N;j++){
        auto& b=bins[rows[slot-N+j].keys[0]];
        int pos=--b.begin,at=k*N+j;
        members[pos]=at;
        px[pos]=x[at].x;py[pos]=x[at].y;pz[pos]=x[at].z;
     }
   }
   for(int id:occupied)bins[id]={};
 }
};
