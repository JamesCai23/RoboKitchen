// Seven-node rod PBD on the assigned device. Distances, bend stiffness,
// friction, contact response and iteration count match material.cpp.
// Cell ordering differs. Eight checkerboard phases permit parallel
// Gauss-Seidel in disjoint 2x2x2 neighbourhoods without lost updates.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
__device__ double bounded(double x,double a,double b){return min(b,max(a,x));}
struct V {
 double x,y,z;
 __device__ V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 __device__ V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 __device__ V operator*(double k)const{return{k*x,k*y,k*z};}
 __device__ double l2()const{return x*x+y*y+z*z;}
};
struct Pose{V o; double a;};
struct Frame {
 V o; double a,s,c;
 __device__ Frame(Pose p):o(p.o),a(p.a),s(sin(p.a)),c(cos(p.a)){}
 __device__ V up()const{return {s,0,c};}
 __device__ V right()const{return {c,0,-s};}
 __device__ V local(V p)const{V q=p-o;return {q.x*c-q.z*s,q.y,q.z*c+q.x*s};}
 __device__ V global(V p)const{return o+right()*p.x+up()*p.z+V{0,p.y,0};}
};
struct Pair{int i,j;};
static constexpr int K=7;
// Node-radius offset of the curved maple bowl. The z support of the
// uninflated contact surface is exactly centre - rz, as on the mesh.
struct Spoon {
 double rx,ry,rz,centre,curve;
 __device__ V separate(V d,double R,double floor)const{
  if(fabs(d.x)>.055 || fabs(d.y)>.024 || d.z<centre-rz-R || d.z>.15)return d;
  double x=d.x/(rx+R),y=(d.y-curve*x*x)/(ry+R),z=(d.z-centre)/(rz+R);
  double n2=x*x+y*y+z*z;
  if(n2<1.){
   double inv=1./sqrt(max(1e-18,n2));
   // A trapped ribbon must slide sideways instead of crossing the pan.
   double h=max(z*inv,(floor-centre)/(rz+R));
   double r=sqrt(max(0.,1.-h*h));
   double span=hypot(x,y);
   x=span>1e-10?x*r/span:0.;
   y=span>1e-10?y*r/span:r;
   d={x*(rx+R),y*(ry+R)+curve*x*x,centre+h*(rz+R)};
  }
  // Inclined shaft above the bowl, tapering toward the neck.
  if(d.z>.012){
   double u=bounded((-.064*d.x+.235*(d.z-.018))/(.064*.064+.235*.235),0.,1.);
   V stem={-.064*u,0.,.018+.235*u},v=d-stem;
   double a=.006+.0025*u-.002*exp(-65*u)+R,l=sqrt(v.l2());
   if(l<a)d=stem+(l>1e-10?v*(a/l):V{0.,a,0.});
  }
  return d;
 }
};

constexpr int N=9716,M=64*32*32,Threads=128,Max=512;
struct State{
 V p[N],v[N];
 int loc[N];
 double stats[4];
 double soft[N/K],mass[N/K],L[2*N];
 Pose frames[6];Spoon spoon;double dt,cover;int onion;
};
// Both the spatial bins and the predicted-distance test are frozen for
// exactly one substep. Cache their candidates, never a solved displacement.
// Keep the original general solver for dense or overflowing tiles.
constexpr int Fast=256, PerWarp=1024, Capacity=8*N*24;
struct Tile {int nodes,offset,first[5];};
struct Work{
 int active,packed[8],overflow[8],nodeCount,pairCount;
 int keys[M],node[8*N],pairs[Capacity];
 Tile tiles[M];
 V prev[N],collision[N];double r[N],motion[N];
 int grid[M],next[N],cells[M],peak,used[40];
 // Within one parity phase all neighbourhoods are disjoint. The same
 // N-element backing store can be reused by the next sequential kernel.
 int ids[N];V p[N],pre[N],pred[N];double radius[N];
};
__device__ int key(int a,int b,int c){return (a&63)|((b&31)<<6)|((c&31)<<11);}
__device__ int corner(int k,int c){return key(k+(c&1),(k>>6)+((c>>1)&1),(k>>11)+(c>>2));}
__global__ void predict(State* s,Work* w){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=N||s->loc[i]<0)return;
 w->r[i]=(.00497-.00096*s->soft[i/K])*bounded(sqrt(s->L[i*2]/.009),.75,1.035);
 w->motion[i]=s->v[i].l2();w->collision[i]={};w->prev[i]=s->p[i];
 s->v[i].z-=9.81*s->dt;
 s->p[i]=s->p[i]+s->v[i]*s->dt;
 V q=s->p[i]*95.;
 int* head=&w->grid[key(int(floor(q.x)),int(floor(q.y)),int(floor(q.z)))];
 // Sorted linked insertion is independent of block scheduling.
 int x=i;
 while(x>=0){
  int y=atomicMax(head,x);head=&w->next[max(x,y)];x=min(x,y);
 }
}
__global__ void bins(Work* w){
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 int occ=0;
 for(int j=0;j<8;j++) if(w->grid[corner(k,j)]>=0)occ|=1<<j;
 // The componentwise minimum cell of a pair owns it.
 if(!(occ&1) && !(occ&2 && occ&((1<<2)|(1<<4)|(1<<6))) &&
    !(occ&4 && occ&((1<<4)|(1<<5))) && !(occ&8 && occ&(1<<4)))return;
 w->keys[atomicAdd(&w->active,1)]=k;
}
__global__ void prepare(State* s,Work* w){
 __shared__ int off[9],ids[Fast],list[4][PerWarp],size[5],base,first,slot;
 __shared__ V pred[Fast];
 int t=threadIdx.x,warp=t/32,lane=t%32;
 for(int at=blockIdx.x;at<w->active;at+=gridDim.x){
  __syncthreads();
  int k=w->keys[at],phase=(k&1)|((k>>5)&2)|((k>>9)&4);
  if(t<8){
   int n=0;
   for(int i=w->grid[corner(k,t)];i>=0;i=w->next[i])++n;
   off[t+1]=n;
  }
  __syncthreads();
  if(!t){off[0]=0;for(int i=1;i<=8;++i)off[i]+=off[i-1];}
  __syncthreads();
  if(off[8]>Fast){
   if(!t)w->cells[phase*(M/8)+atomicAdd(w->overflow+phase,1)]=k;
   continue;
  }
  if(t<8){
   int pos=off[t];
   for(int i=w->grid[corner(k,t)];i>=0;i=w->next[i]){
    ids[pos]=i;pred[pos++]=w->prev[i]+s->v[i]*s->dt;
   }
  }
  __syncthreads();
  int used=0;
  // Lexicographic order (XOR mask, cyclic round, lane). Same-round
  // endpoints are disjoint. Drop only candidates excluded in all passes.
  for(int m=0;m<8;m++){
   int h=m&-m;
   int a=m?((warp&(h-1))|((warp&~(h-1))<<1)):0,b=a^m;
   if((a&b)||(!m&&warp))continue;
   int na=off[a+1]-off[a],nb=off[b+1]-off[b];
   if(na>nb){int q=a;a=b;b=q;q=na;na=nb;nb=q;}
   for(int r=0;r<na*nb;r+=32){
    int d=(r+lane)/na,u=r+lane-d*na;
    int i=off[a]+u,j=off[b]+(m?(u+d>=nb?u+d-nb:u+d):(d>=u?d-u:d+nb-u));
    bool ok=d<nb&&(m||j>i)&&ids[i]/K!=ids[j]/K&&(pred[i]-pred[j]).l2()<.0104*.0104;
    unsigned take=__ballot_sync(0xffffffffu,ok);
    int pos=used+__popc(take&((1u<<lane)-1u));
    if(ok&&pos<PerWarp)list[warp][pos]=(m<<24)|(d<<16)|(i<<8)|j;
    used+=__popc(take);
   }
  }
  if(!lane)size[warp+1]=used;
  __syncthreads();
  if(!t){
   size[0]=0;bool dense=false;
   for(int u=1;u<=4;++u){dense|=size[u]>PerWarp;size[u]+=size[u-1];}
   slot=-1;
   if(size[4]){
    first=atomicAdd(&w->pairCount,size[4]);
    if(dense||first+size[4]>Capacity)w->cells[phase*(M/8)+atomicAdd(w->overflow+phase,1)]=k;
    else{
     // Each phase consists of disjoint neighbourhoods, hence <= N nodes.
     base=atomicAdd(&w->nodeCount,off[8]);
     slot=phase*(M/8)+atomicAdd(w->packed+phase,1);
     Tile &job=w->tiles[slot];
     job.offset=base;job.nodes=off[8];
     for(int u=0;u<=4;u++)job.first[u]=first+size[u];
    }
   }
  }
  __syncthreads();
  if(slot>=0){
   for(int j=t;j<off[8];j+=blockDim.x)w->node[base+j]=ids[j];
   for(int j=lane;j<used;j+=32)w->pairs[first+size[warp]+j]=list[warp][j];
  }
 }
}
__global__ void packedContacts(State* s,Work* w,int phase){
 __shared__ V p[Fast],pre[Fast];
 __shared__ double r[Fast];
 __shared__ int ids[Fast];
 int t=threadIdx.x,warp=t/32,lane=t%32;
 double press=0.;
 for(int at=blockIdx.x;at<w->packed[phase];at+=gridDim.x){
  __syncthreads();
  const Tile& job=w->tiles[phase*(M/8)+at];
  int count=job.nodes,offset=job.offset;
  for(int i=t;i<count;i+=blockDim.x){
   int j=w->node[offset+i];
   ids[i]=j;p[i]=s->p[j];pre[i]=w->prev[j];r[i]=w->r[j];
  }
  int atPair=job.first[warp],end=job.first[warp+1];
  // Cache up to 32 consecutive candidates in the warp. A split round
  // may straddle two loads, but no two of its pairs touch the same node.
  int last=min(atPair+32,end);
  int item=atPair+lane<last?w->pairs[atPair+lane]:0x7fffffff;
  __syncthreads();
  for(int mask=0;mask<8;mask++){
   while(atPair<end){
    int order=__shfl_sync(0xffffffffu,item>>16,(atPair-job.first[warp])&31);
    if((order>>8)!=mask)break;
    bool take=(item>>16)==order;
    int step=__popc(__ballot_sync(0xffffffffu,take));
    if(take){
     int i=(item>>8)&255,j=item&255;
     V n=p[i]-p[j];double l2=n.l2(),r0=r[i]+r[j];
     if(l2<r0*r0&&l2>1e-16){
      double len=sqrt(l2);
      V c=n*(.28*(r0/len-1))-(n-(pre[i]-pre[j]))*.065;
      p[i]=p[i]+c;p[j]=p[j]-c;
      press+=s->mass[max(ids[i],ids[j])/K]/K*(r0-len)*.28/(s->dt*s->dt);
     }
     item=0x7fffffff;
    }
    __syncwarp();
    atPair+=step;
    if(atPair==last&&atPair<end){
     last=min(atPair+32,end);
     item=atPair+lane<last?w->pairs[atPair+lane]:0x7fffffff;
    }
   }
   __syncthreads();
  }
  for(int i=t;i<count;i+=blockDim.x)s->p[ids[i]]=p[i];
 }
 if(press)atomicAdd(&s->stats[2],press);
}
__global__ void contacts(State* s,Work* w,int phase,int pass){
 for(int at=blockIdx.x;at<w->overflow[phase];at+=gridDim.x){
 __syncthreads();
 int k=w->cells[phase*(M/8)+at],t=threadIdx.x;
 __shared__ int off[9],sids[Max],base;
 __shared__ V sp[Max],spre[Max],spred[Max];
 __shared__ double sr[Max];
 if(t<8){
  int n=0;
  for(int i=w->grid[corner(k,t)];i>=0;i=w->next[i])++n;
  off[t+1]=n;
 }
 __syncthreads();
 if(!t){off[0]=0;for(int i=1;i<=8;i++)off[i]+=off[i-1];}
 __syncthreads();
 bool dense=off[8]>Max;
 if(dense){
  if(!t){
   base=atomicAdd(&w->used[pass],off[8]);
   atomicMax(&w->peak,base+off[8]>N?N+1:off[8]);
  }
  __syncthreads();
  if(base+off[8]>N)return;
 }
 int* ids=dense?w->ids+base:sids;
 V* p=dense?w->p+base:sp;
 V* pre=dense?w->pre+base:spre;
 V* pred=dense?w->pred+base:spred;
 double* r=dense?w->radius+base:sr;
 if(t<8){
  int id=off[t];
  for(int i=w->grid[corner(k,t)];i>=0;i=w->next[i])ids[id++]=i;
 }
 __syncthreads();
 for(int i=t;i<off[8];i+=blockDim.x){
  int j=ids[i];p[i]=s->p[j];pre[i]=w->prev[j];r[i]=w->r[j];
  pred[i]=pre[i]+s->v[j]*s->dt;
 }
 __syncthreads();
 // For fixed XOR the cell pairs are disjoint. Cycle the longer
 // list against the shorter. Each node participates at most once per round.
 double press=0;
 int warp=t/32,lane=t&31;
 for(int mask=0;mask<8;mask++){
  int a=0,b=0;
  if(mask){
   int h=mask&-mask;
   a=(warp&(h-1))|((warp&~(h-1))<<1);b=a^mask;
  }
  if(!(a&b) && (mask||!warp)){
   int na=off[a+1]-off[a],nb=off[b+1]-off[b];
   if(na>nb){int c=a;a=b;b=c;c=na;na=nb;nb=c;}
   if(na)for(int d=0;d<nb;d++){
    for(int u=lane;u<na;u+=32){
     int i=off[a]+u,j=off[b]+(u+d>=nb?u+d-nb:u+d);
     if(!mask){j=off[b]+(d>=u?d-u:d+nb-u);if(j<=i)continue;}
     if(ids[i]/K==ids[j]/K || (pred[i]-pred[j]).l2()>=.0104*.0104)continue;
     V n=p[i]-p[j];double l2=n.l2(),r0=r[i]+r[j];
     if(l2<r0*r0&&l2>1e-16){
      double len=sqrt(l2);
      V c=n*(.28*(r0/len-1))-(n-(pre[i]-pre[j]))*.065;
      p[i]=p[i]+c;p[j]=p[j]-c;
      press+=s->mass[max(ids[i],ids[j])/K]/K*(r0-len)*.28/(s->dt*s->dt);
     }
    }
    __syncwarp();
   }
  }
  __syncthreads();
 }
 for(int i=t;i<off[8];i+=blockDim.x)s->p[ids[i]]=p[i];
 if(press)atomicAdd(&s->stats[2],press);
 }
}
__global__ void bonds(State* s){
 int first=(blockIdx.x*blockDim.x+threadIdx.x)*K;
 if(first>=N||s->loc[first]<0)return;
 auto p=s->p;auto L=s->L;auto soft=s->soft;int onionBegin=s->onion;
 for(int i=first;i<first+K;i++){
   for(int d=1;d<=2&&i%K+d<K;d++){
    V n=p[i+d]-p[i];double l=sqrt(n.l2()+1e-16);
    V c=n*((d==1?.46:.21-.14*soft[i/K])*(1-L[2*i+d-1]*(1-soft[i/K]*.065)/l));
    p[i]=p[i]+c;p[i+d]=p[i+d]-c;
   }
   if(i%K>0&&i%K<K-1){
    V bend=p[i-1]+p[i+1]-p[i]*2;
    // The raw onion has a non-zero preferred curvature. Derive its
    // second difference from the two segment lengths and chord.
    double gain=.055-.036*soft[i/K];
    if(i>=onionBegin){
     double a=L[2*(i-1)],b=L[2*i],chord=L[2*(i-1)+1];
     double rest=sqrt(max(0.,2*(a*a+b*b)-chord*chord))*(1-.16*soft[i/K]);
     gain*=bounded(1.-rest/sqrt(bend.l2()+1e-16),-1.,1.);
    }
    V c=bend*gain;
    p[i]=p[i]+c;p[i-1]=p[i-1]-c*.5;p[i+1]=p[i+1]-c*.5;
   }

 }
}
__global__ void supports(State* s,Work* w,bool final){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=N||s->loc[i]<0)return;
 auto p=s->p;auto v=s->v;auto frames=s->frames;auto spoon=&s->spoon;
 auto mass=s->mass;auto loc=s->loc;auto prev=w->prev;
 auto r=w->r;auto collision=w->collision;auto motion=w->motion;
 double force=0,work=0,dt=s->dt,covered=s->cover;
 Frame A=frames[0],B=frames[1],P=frames[2],D=frames[3];V S=frames[4].o;
   int& l=loc[i];double R=r[i]; V old=p[i];
   if(l==1||l==2){
    const Frame& t=l==1?A:B;double rad=l==1?.122:.083; V u=t.local(p[i]);
    if(u.x>rad) l=3;
    else {
     u.z=max(u.z,R);
     u.y=bounded(u.y,-rad+R,rad-R);u.x=max(-rad+R,u.x);
     if(u.z<=R+.0001) u.x-=.15*(u.x-t.local(prev[i]).x);
     p[i]=t.global(u);
    }
   }
   if(l==3&&P.local(p[i]).z<.115)l=4;
   if(l==4||l==5||l==6){
    if(l==4&&P.a>.7&&P.local(p[i]).z>.122)l=5;
    if(l==5&&D.local(p[i]).z<.075)l=6;
    if(l!=5){
     const Frame& t=l==4?P:D;
     V q=t.a==0?p[i]-t.o:t.local(p[i]); double rad=sqrt(q.x*q.x+q.y*q.y+1e-18);
     double bound=(l==4?.14:.123+.45*min(q.z,.075))-R;
     if(rad>bound){q.x*=bound/rad;q.y*=bound/rad;}
     q.z=max(q.z,R);
     if(l==4&&covered>0) q.z=min(q.z,.112-R);
     p[i]=t.a==0?q+t.o:t.global(q);
     if(l==4&&S.z<.17&&fabs(S.x-P.o.x)<.14&&fabs(S.y-P.o.y)<.14){
      V diff=p[i]-S;
      V c=spoon->separate(diff,R,P.o.z+R-S.z)-diff;
      force+=sqrt(c.l2())*mass[i/K]/(dt*dt*K);
      p[i]=p[i]+c;
     }
    }
   }
   V dp=p[i]-old;
   collision[i]=collision[i]+dp;
   // Static constraint impulses carry weight without acoustic work.
   work+=sqrt(dp.l2()*(old-prev[i]).l2())*mass[i/K]/(K*dt*dt)*min(1.,motion[i]/.0064);

 if(force)atomicAdd(&s->stats[0],force);
 if(work)atomicAdd(&s->stats[1],work);
 if(final){
  V vel=(p[i]-prev[i])*(1/dt);double speed=sqrt(vel.l2());
  double damp=(l==3||l==5)?.993:(l<3?.89:.78);
  if(collision[i].l2()>1.e-10)damp*=.76;
  // Film drag on supported tissue is relative to the moving pan.
  // Use its measured displacement, including rotation, over this solve.
  // Airborne strands and the stationary ceramic keep the world frame.
  if(loc[i]==4 && ((P.o-frames[5].o).l2()>0. || P.a!=frames[5].a)){
   Frame prior=frames[5];
   V surfaceVelocity=(P.global(prior.local(prev[i]))-prev[i])*(1./dt);
   V candidate=surfaceVelocity+(vel-surfaceVelocity)*damp;
   v[i]=candidate*min(1.,1.6/(sqrt(candidate.l2())+1e-10));
  }else v[i]=vel*min(damp,1.6/(speed+1e-10));
  atomicMax((unsigned long long*)&s->stats[3],__double_as_longlong(sqrt(v[i].l2())));
 }
}
#define CHECK(call) do{auto status=(call);if(status!=cudaSuccess){fprintf(stderr,"Packing %d %s\n",__LINE__,cudaGetErrorString(status));return -1;}}while(0)
extern "C" int solve(int n,V* p,V* v,double* L,int* loc,double* soft,double* mass,Pose* frames,double* info,const Spoon* spoon,double dt,int it,int onionBegin,int steps){
 static State *s=nullptr,*h;static Work *w;static cudaStream_t stream;
 static cudaGraphExec_t graphs[2]={};
 if(n!=N||it!=5||(steps!=1&&steps!=4))return -2;
 if(!s){
  CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  CHECK(cudaMalloc(&s,sizeof(State)));CHECK(cudaMalloc(&w,sizeof(Work)));CHECK(cudaMallocHost(&h,sizeof(State)));
 }
 auto &executable=graphs[steps==4];
 if(!executable){
  cudaGraph_t graph;
  CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
  CHECK(cudaMemcpyAsync(s,h,sizeof(State),cudaMemcpyHostToDevice,stream));
  CHECK(cudaMemsetAsync(&w->peak,0,sizeof(w->peak),stream));
  for(int sub=0;sub<steps;++sub){
   // No intervening carrier inputs during the four ceramic substeps.
   // Integrate gravity each time, rebuild contacts and sum work and force.
   if(sub)CHECK(cudaMemsetAsync(&s->stats[3],0,sizeof(double),stream));
   CHECK(cudaMemsetAsync(w->grid,0xff,sizeof(w->grid)+sizeof(w->next),stream));
   CHECK(cudaMemsetAsync(w,0,offsetof(Work,keys),stream));
   CHECK(cudaMemsetAsync(w->used,0,sizeof(w->used),stream));
   predict<<<(N+127)/128,128,0,stream>>>(s,w);bins<<<M/128,128,0,stream>>>(w);
   prepare<<<4096,Threads,0,stream>>>(s,w);
   for(int rep=0;rep<it;rep++){
    for(int c=0;c<8;c++){
     packedContacts<<<640,Threads,0,stream>>>(s,w,c);
     contacts<<<64,Threads,0,stream>>>(s,w,c,8*rep+c);
    }
    bonds<<<(N/K+63)/64,64,0,stream>>>(s);
    supports<<<(N+127)/128,128,0,stream>>>(s,w,rep==it-1);
   }
  }
  CHECK(cudaMemcpyAsync(h,s,offsetof(State,soft),cudaMemcpyDeviceToHost,stream));
  CHECK(cudaMemcpyAsync(&h->onion,&w->peak,sizeof(int),cudaMemcpyDeviceToHost,stream));
  CHECK(cudaStreamEndCapture(stream,&graph));CHECK(cudaGraphInstantiate(&executable,graph,0));
  CHECK(cudaGraphDestroy(graph));
 }
 memcpy(h->p,p,sizeof(h->p));memcpy(h->v,v,sizeof(h->v));memcpy(h->loc,loc,sizeof(h->loc));
 memcpy(h->L,L,sizeof(h->L));memcpy(h->mass,mass,sizeof(h->mass));memcpy(h->soft,soft,sizeof(h->soft));memcpy(h->frames,frames,sizeof(h->frames));
 h->spoon=*spoon;h->dt=dt;h->onion=onionBegin;h->cover=info[4];memset(h->stats,0,sizeof(h->stats));
 CHECK(cudaGraphLaunch(executable,stream));CHECK(cudaStreamSynchronize(stream));
 if(h->onion>N)return -3;
 static int high=Max;
 if(h->onion>high){high=h->onion;fprintf(stderr,"DENSE_NODES %d\n",high);}
 memcpy(p,h->p,sizeof(h->p));memcpy(v,h->v,sizeof(h->v));memcpy(loc,h->loc,sizeof(h->loc));
 for(int j=0;j<3;j++)info[j]+=h->stats[j];
 info[3]=h->stats[3];return 0;
}
