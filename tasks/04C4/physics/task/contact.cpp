// Unilateral contact. Metres, seconds, grams. Cut-plane orientation is
// constrained by the wet face. Project the *actual* triangulation along
// gravity, retaining both faces (especially important for the rounded ends).
#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
#include <array>
using namespace std;
using V=array<double,3>;
struct Floor {
 double z;
 int id;
};
struct Extent {
 double top=-100, bottom=100;
};
constexpr double step=.0005;
constexpr int width=640;
constexpr double mid=(width-1)*.5;
inline double coord(int i){return (i-mid)*step;}
inline int left(double x){return max(0,int(ceil(mid+x/step)));}
inline int right(double x){return min(width-1,int(floor(mid+x/step)));}
double pan(double r){
 // The inner polyline in surface.pools, in local metres.
 if(r<=.113)return 0;
 if(r<.125)return (r-.113)*.5;
 if(r<.135)return .006+(r-.125)*1.5;
 if(r<.143)return .021+(r-.135)*3.5;
 return .049+(r-.143)*3.25;
}
struct Sheet {
 vector<Floor> floor;
 vector<Extent> cells;
 vector<int> used;
 Sheet(bool terrain=true):floor(terrain?width*width:0),cells(width*width){
  if(!terrain)return;
  for(int i=0;i<width;i++)for(int j=0;j<width;j++)
   floor[i*width+j]={pan(hypot(coord(i),coord(j))),-1};
 }
 void triangle(V a,V b,V c){
  double bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1];
  double D=bx*cy-by*cx;
  if(abs(D)<1.e-15)return;
  double k=1/D;
  int x0=left(min({a[0],b[0],c[0]})),x1=right(max({a[0],b[0],c[0]}));
  int y0=left(min({a[1],b[1],c[1]})),y1=right(max({a[1],b[1],c[1]}));
  for(int i=x0;i<=x1;++i){
   double x=coord(i)-a[0];
   for(int j=y0;j<=y1;++j){
    double y=coord(j)-a[1];
    double u=(x*cy-y*cx)*k,v=(bx*y-by*x)*k;
    if(min({u,v,1-u-v})<-1.e-8)continue;
    double z=a[2]+(b[2]-a[2])*u+(c[2]-a[2])*v;
    int h=i*width+j;
    auto &e=cells[h];
    if(e.top==-100)used.push_back(h);
    e.bottom=min(e.bottom,z);e.top=max(e.top,z);
   }
  }
 }
};
// Allocate the true pan floor and per-thread workspaces during reset.
// No contact or transition is integrated here.
static const Sheet &pan_floor(){static const Sheet base;return base;}
static vector<Floor> &work_floor(){static vector<Floor> bed=pan_floor().floor;return bed;}
static Sheet &scratch_sheet(){static thread_local Sheet piece(false);return piece;}
extern "C" void prepare_pan(){
 (void)work_floor();
 #pragma omp parallel num_threads(4)
 {scratch_sheet().used.reserve(8192);}
}
extern "C" void seat(int n,V *p,V *v,double *g,V *r,V *verts,int *faces,int *offset,
                      double dt,double *report){
 // p is local to PAN. Dice are already in the oil when the cuts arrive.
 // Each entry in the depth buffer comes from a food surface or the pan.
 // Each independent surface raster is local to one thread. Merge cells in
 // original triangle insertion order, then resolve weight in gravity order.
 struct Cell {int h;Extent e;};
 static vector<Cell> raster[60];
 #pragma omp parallel for schedule(static) num_threads(4)
 for(int id=0;id<60;id++){
  auto &piece=scratch_sheet();
  auto &out=raster[id];out.clear();
  for(int t=offset[id];t<offset[id+1];t++)
   piece.triangle(verts[faces[t*3]],verts[faces[t*3+1]],verts[faces[t*3+2]]);
  for(int h:piece.used){
   out.push_back({h,piece.cells[h]});
   piece.cells[h]=Extent{};
  }
  piece.used.clear();
 }
 // Sparse reset of the original 0.5 mm depth buffer. Only locations
 // written by this solve need restoration, including stacked portions.
 const auto &empty=pan_floor();
 auto &bed=work_floor();
 static vector<int> touched;
 static vector<Cell> dice;
 vector<int> order(n);
 iota(order.begin(),order.end(),0);
 stable_sort(order.begin(),order.end(),[&](int a,int b){
  if((a<60)!=(b<60))return a>=60;
  return p[a][2]<p[b][2];
 });
 for(int id:order){
  auto &x=p[id];
  auto &rad=r[id];
  auto &surface=id>=60?dice:raster[id];
  if(id>=60){
   dice.clear();
   // Use the flat centre of each bevelled face for load transfer.
   for(int i=left(x[0]-.82*rad[0]);i<=right(x[0]+.82*rad[0]);i++)
    for(int j=left(x[1]-.82*rad[1]);j<=right(x[1]+.82*rad[1]);j++){
     dice.push_back({i*width+j,{rad[2],-rad[2]}});
    }
  }
  double stop=-100;int hit=-2,cell=-1;
  for(const auto &c:surface){
   int h=c.h;
   auto f=bed[h];double z=f.z-c.e.bottom;
   if(z>stop){hit=f.id;stop=z;cell=h;}
  }
  double* out=report+id*8;
  out[0]=-2;out[1]=x[2]-stop;
  if(cell>=0 && x[2]<=stop+1e-10){
   double incoming=v[id][2];
   double dv=max(0.,(hit<0?0.:v[hit][2])-incoming);
   x[2]=stop;v[id][2]+=dv;
   out[0]=hit;out[1]=0.;out[2]=coord(cell/width);out[3]=coord(cell%width);
   out[4]=bed[cell].z;
   out[5]=dv*g[id]*.001;
   out[6]=max(0.,dv-9.81*dt)*g[id]*.001;
  }
  for(const auto &c:surface){
   auto& f=bed[c.h];double z=x[2]+c.e.top;
   if(z>f.z){
    if(f.id==-1)touched.push_back(c.h);
    f={z,id};
   }
  }
 }
 for(int h:touched)bed[h]=empty.floor[h];
 touched.clear();
 // Propagate normal impulse through every supporting body to the vessel.
 for(auto it=order.rbegin();it!=order.rend();++it){
  double* row=report+*it*8;
  row[7]+=row[5];
  if(row[0]>=0)report[8*int(row[0])+7]+=row[7];
 }
}

// Rounded dice lie inside their measured bounds. Use the outer faces in
// the normal solve, and keep the cooked film clearance below 0.1 mm.
// Wet contact is unilateral. The local ribbon limits downward motion.
// A minimum translation axis lets two dice on the same strip slide apart.
#include "cut_contact.h"
struct Pair {int a,b;};
// Only onion participates in the box constraints. Index onion centres in
// 12 mm cells and query the Minkowski sum including the original Verlet
// skin. A bucket collision only adds exact tests. Traverse confirmed pairs
// in the original sorted order even when both members are onion.
struct Neighbours {
 // Share writable scratch storage across the eight serial solves.
 vector<int> idx,scratch,rank;
 vector<V> origin;
 vector<Pair> pairs,forward;
 vector<double> low;
 vector<vector<int>> candidate;
 vector<V> reference;
 vector<int> next;
 static int cell(double x){return int(floor(x/.012));}
 static int hash3(int x,int y,int z){return (x+71*y+1409*z)&8191;}
 void rebuild(int n,V *p,V *r,int *on,double skin){
  reference.assign(p,p+n);
  candidate.resize(n);
  next.resize(n);
  int head[8192];fill(head,head+8192,-1);
  V maxr{};
  for(int i=0;i<n;i++){
   candidate[i].clear();
   if(!on[i])continue;
   for(int k=0;k<3;k++)maxr[k]=max(maxr[k],r[i][k]);
   int h=hash3(cell(p[i][0]),cell(p[i][1]),cell(p[i][2]));
   next[i]=head[h];head[h]=i;
  }
  for(int i=0;i<n;i++){
   int lo[3],hi[3];
   for(int k=0;k<3;k++){
    double span=r[i][k]+maxr[k]+.0005+skin+1e-10;
    lo[k]=cell(p[i][k]-span);hi[k]=cell(p[i][k]+span);
   }
   for(int a=lo[0];a<=hi[0];++a)for(int b=lo[1];b<=hi[1];++b)for(int c=lo[2];c<=hi[2];++c){
    for(int j=head[hash3(a,b,c)];j>=0;j=next[j]){
     if(on[i]&&j<=i)continue;
     if(abs(p[i][0]-p[j][0])>r[i][0]+r[j][0]+.0005+skin+1e-10)continue;
     if(abs(p[i][1]-p[j][1])>r[i][1]+r[j][1]+.0005+skin)continue;
     if(abs(p[i][2]-p[j][2])>r[i][2]+r[j][2]+.0005+skin)continue;
     if(cell(p[j][0])!=a||cell(p[j][1])!=b||cell(p[j][2])!=c)continue;
     candidate[i].push_back(j);candidate[j].push_back(i);
    }
   }
  }
 }
};
static double project_boxes(int n,V* p,V* v,V* r,double* g,double* floor,
                            int* on,int* support,double dt,int panOnly,Cuts *cuts,double *report,Neighbours &nearby){
 auto &idx=nearby.idx;
 bool continuing=int(idx.size())==n;
 if(!continuing){idx.resize(n);iota(idx.begin(),idx.end(),0);}
 auto &origin=nearby.origin;origin.assign(p,p+n);
 auto &pairs=nearby.pairs;

 double impulse=0;
 // A Verlet list is a conservative superset. A body can shift by <=
 // half the skin before rebuilding. The original x order, exactly tested
 // candidates, pass count and serial Gauss-Seidel order remain binding.
 constexpr double skin=.001;
 auto &reference=nearby.reference;
 auto &candidate=nearby.candidate;
 auto &rank=nearby.rank;rank.resize(n);
 auto &scratch=nearby.scratch;scratch.resize(n);
 // Re-use the last X order only as the starting permutation for sorting.
 // The first sweep and any ties retain the original std::sort tie order.
 auto reorder=[&](int pass,const vector<double>& low){
  auto less=[&](int a,int b){return low[a]<low[b];};
  if(pass || continuing){
   // Strict order also rules out ties. Otherwise preserve the previous
   // permutation and its tie fallback exactly.
   int first=1;
   while(first<n && less(idx[first-1],idx[first]))++first;
   if(first==n)return false;
   scratch=idx;
   bool tied=false;
   for(int k=first;k<n;k++){
    int a=scratch[k],j=k;
    while(j && less(a,scratch[j-1])){scratch[j]=scratch[j-1];--j;}
    tied|=j && low[a]==low[scratch[j-1]];
    scratch[j]=a;
   }
   if(!tied){idx.swap(scratch);return true;}
  }
  // Substep zero of each projection started from the identity in 107.
  // Restore that exact tie order when we cannot prove strict ordering.
  if(!pass && continuing)iota(idx.begin(),idx.end(),0);
  sort(idx.begin(),idx.end(),less);return true;
 };
 auto &low=nearby.low;low.resize(n);
 for(int pass=0;pass<60;++pass){
  if(pass%4==0){
   pairs.clear();
   bool rebuild=reference.empty();
   for(int i=0;i<n;i++){
    low[i]=p[i][0]-r[i][0];
    if(!rebuild)for(int d=0;d<3;d++)
     if(abs(reference[i][d]-p[i][d])>skin*.49999)rebuild=true;
   }
   bool reordered=reorder(pass,low);
   if(rebuild)nearby.rebuild(n,p,r,on,skin);
   // Batch candidate indices in sweep order. Reuse that order only
   // while both the sorted permutation and the Verlet list are intact.
   auto &forward=nearby.forward;
   if(reordered && !rebuild){
    for(int k=0;k<n;k++)rank[idx[k]]=k;
    reordered=false;
    int lastA=-1,lastB=-1;
    for(auto edge:forward){
     int i=rank[edge.a],j=rank[edge.b];
     if(i>=j || i<lastA || (i==lastA && j<=lastB)){reordered=true;break;}
     lastA=i;lastB=j;
    }
   }
   if(rebuild || reordered){
    forward.clear();
    for(int k=0;k<n;k++)rank[idx[k]]=k;
    for(int k=0;k<n;k++){
     int i=idx[k];
     const auto first=forward.size();
     for(int j:candidate[i])if(rank[j]>k)forward.push_back({i,j});
     if(forward.size()>first+1)
      sort(forward.begin()+first,forward.end(),[&](Pair a,Pair b){return rank[a.b]<rank[b.b];});
    }
   }
   for(auto edge:forward){
    int i=edge.a,j=edge.b;
    if(low[j]>p[i][0]+r[i][0]+.0005)continue;
    if(abs(p[j][1]-p[i][1])>r[i][1]+r[j][1]+.0005)continue;
    if(abs(p[j][2]-p[i][2])>r[i][2]+r[j][2]+.0005)continue;
    pairs.push_back(edge);
   }
  }
  double peak=0;
  for(const auto& pair:pairs){
   int i=pair.a,j=pair.b;
   V d;
   for(int a=0;a<3;a++)d[a]=r[i][a]+r[j][a]+.000048-abs(p[i][a]-p[j][a]);
   if(min({d[0],d[1],d[2]})<=0)continue;
   int k=d[0]<d[1]?0:1;
   if(d[2]<(panOnly?.27:.74)*d[k])k=2;
   peak=max(peak,d[k]);
   if(p[i][k]<p[j][k])swap(i,j);
   double dj=d[k]*g[i]/(g[i]+g[j]);
   if(k==2){
    dj=min(dj,max(0.,p[j][k]-floor[j]));
    support[i]=j;
   }
   p[j][k]-=dj;p[i][k]+=d[k]-dj;
   double approach=v[j][k]-v[i][k];
   if(approach>0){
    double J=approach*g[i]*g[j]/(g[i]+g[j]);
    v[i][k]+=J/g[i];v[j][k]-=J/g[j];
    if(approach>.095)impulse+=.001*J;
   }
  }
  if(peak<.000002&&pass%4==0)break;
 }
 // Preserve the rigid onion bounds even when several compliant leaf
 // proxies jam against a slice. Resolve any residual along the least
 // compressed axis. The film and the leaves take the elastic strain.
 // Avoid an O(dice^2) sweep if all onion boxes are already separated.
 // The broad-phase skin is valid only until half-skin displacement.
 // On escape or any overlap, run the entire original ordered projection.
 auto need_sweep=[&](){
  for(int i=0;i<n;i++)if(on[i]){
   for(int k=0;k<3;k++)if(abs(reference[i][k]-p[i][k])>skin*.49999)return true;
   for(int j:candidate[i])if(j>i && on[j] &&
       r[i][0]+r[j][0]>abs(p[i][0]-p[j][0]) &&
       r[i][1]+r[j][1]>abs(p[i][1]-p[j][1]) &&
       r[i][2]+r[j][2]>abs(p[i][2]-p[j][2]))return true;
  }
  return false;
 };
 if(!panOnly && need_sweep()){
  vector<int> dice;
  for(int i:idx)if(on[i])dice.push_back(i);
  for(int it=0;it<12;++it){
   bool more=false;
   sort(dice.begin(),dice.end(),[&](int a,int b){return p[a][0]-r[a][0]<p[b][0]-r[b][0];});
   for(int k=0;k<(int)dice.size();k++){
    int a=dice[k];
    for(int l=k+1;l<(int)dice.size();l++){
     int b=dice[l];
     if(p[b][0]-r[b][0]>p[a][0]+r[a][0]+.00002)break;
     V d;
     for(int t=0;t<3;t++)d[t]=r[a][t]+r[b][t]-abs(p[a][t]-p[b][t]);
     int t=min_element(d.begin(),d.end())-d.begin();
     if(d[t]<=0)continue;
     more=true;
     int top=a,low=b;
     if(p[top][t]<p[low][t])swap(top,low);
     double z=d[t]+.000012;
     double move=t==2?min(z*.5,max(0.,p[low][2]-floor[low])):z*.5;
     p[top][t]+=z-move;p[low][t]-=move;
    }
   }
   if(!more)break;
  }
 }
 // The gravity solve uses the final lateral coordinates on every wet
 // substep, even with no onion present, during transport and at rest.
 if(cuts)impulse+=cuts->normal(p,v,g,support,dt,report);
 // Transport tangential slip in the wet film, damping the elastic return.
 for(int i=0;i<n;++i)
  for(int k=0;k<2;k++)v[i][k]+=.14*clamp((p[i][k]-origin[i][k])/dt,-.08,.08);
 return impulse;
}

extern "C" double separate(int n,V *p,V *v,V *r,double *g,double *floor,int *on,int *support,
                           double dt,int panOnly,Cuts *cuts,double *report){
 Neighbours nearby;
 return project_boxes(n,p,v,r,g,floor,on,support,dt,panOnly,cuts,report,nearby);
}

// Eight wet substeps. Read bridge hosts from a simultaneous snapshot,
// including their incoming velocity. Then resolve projected contacts.
// All offsets, film thickness and velocities are in world metres and seconds.
using Index=long long;
extern "C" void wet(int n,Cuts *cuts,V *p,V *v,V *radius,V *r,double *g,int *on,
 int *pair,double *rows,Index *site,Index *lot,Index *bridge,Index *touch,
 bool *freeBody,bool *lateral,bool *filled,V *guided,V *offset,V *trace,V *q,
 double *height,double *H,V *target,V *pan,V *bowls,double *params,double *obs){
 const double dt=.05/8,flow=params[0],liquid=params[1],bind=params[2];
 int carry=int(params[3]),tick=int(params[4]);
 Neighbours nearby; // Radii and lot membership are fixed for exactly this call.
 vector<V> prev(n),incoming(n);
 vector<double> base(n);
 auto dist=[](const V &a,const V &b){
  double x=a[0]-b[0],y=a[1]-b[1];return sqrt(x*x+y*y);
 };
 auto norm=[](const V &a){return sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);};
 for(int sub=0;sub<8;sub++){
  copy(p,p+n,prev.begin());copy(v,v+n,incoming.begin());
  for(int k=0;k<n;k++){
   int group=site[k]/792;
   V a=trace[(group*8+sub)*792+site[k]%792],u;
   height[k]+=clamp(H[k]-height[k],-.00045,.00045);
   V &t=target[k];
   for(int h=0;h<3;h++){
    u[h]=(a[h]-q[k][h])/dt;
    t[h]=a[h]+(h==2?height[k]:k<60?offset[k][h]:0.);
    if(lateral[k])t[h]=a[h]+guided[k][h];
    if(bridge[k]>=0){
     u[h]=incoming[bridge[k]][h];
     t[h]=prev[bridge[k]][h]+offset[k][h]+dt*u[h];
    }
   }
   q[k]=a;
   double support=(dist(a,*pan)<.14?(*pan)[2]:dist(a,bowls[group])<.118?bowls[group][2]:0.)+r[k][2];
   t[2]=max(t[2],support);
   if(freeBody[k]){
    V d=minus3(t,p[k]);
    double gain=min(19.,.108/max(1.e-7,norm(d)));
    bool submerged=p[k][2]<(*pan)[2]+liquid/49000+.004;
    double gravity=submerged?.23:9.81,drag=submerged?31.:1.6;
    for(int h=0;h<3;h++){
     double fall=h==2?gravity:0.;
     v[k][h]+=dt*(-fall-drag*v[k][h]+flow*(66*(d[h]*gain-v[k][h])+fall));
     p[k][h]+=dt*v[k][h];
    }
    double distance=dist(p[k],*pan),rim=.143-max(radius[k][0],radius[k][1]);
    for(int h=0;h<2;h++)
     p[k][h]=(*pan)[h]+(p[k][h]-(*pan)[h])*min(1.,rim/max(distance,.00001));
    base[k]=(*pan)[2]+r[k][2]+max(0.,min(rim,distance)-.113)*.53;
    if(p[k][2]<base[k]){p[k][2]=base[k];v[k][2]=0.;}
    double dz=p[k][2]-t[2];
    if(!lateral[k]&&dist(p[k],a)<min(.003,r[k][0]+.0008)&&dz<.0006&&dz>-.0025&&
       (bind>.015||lot[k]==130)&&!filled[group]&&group!=carry){
     freeBody[k]=false;touch[k]=tick;
    }
   }
   if(!freeBody[k]){
    V force;
    for(int h=0;h<3;h++){
     double err=t[h]-p[k][h]-dt*u[h],dv=u[h]-v[k][h];
     force[h]=err*3900.+dv*102.;
     if(h==2&&k<60&&rows[7*k]>=0)force[h]=max(0.,force[h]);
     if(lateral[k])force[h]+=err*6300.+dv*19.;
    }
    double scale=min(1.,58./max(1.e-9,norm(force)));
    for(int h=0;h<3;h++){
     v[k][h]+=dt*(force[h]*scale-(h==2?9.81:0.));
     p[k][h]+=dt*v[k][h];
    }
    base[k]=lateral[k]?support:t[2];
    if(p[k][2]<base[k]){
     double speed=u[2]-v[k][2]-9.81*dt;
     if(speed>.095)obs[0]+=.001*(speed*g[k]);
     p[k][2]=base[k];v[k][2]=max(v[k][2],u[2]);
    }
   }
  }
  fill(pair,pair+n,-1);
  obs[1]+=project_boxes(n,p,incoming.data(),radius,g,base.data(),on,pair,dt,0,cuts,rows,nearby);
  for(int k=0;k<60;k++){
   obs[2]+=rows[7*k]>=0;
   obs[3]=max(obs[3],rows[7*k+4]);
   obs[4]+=rows[7*k+5];
  }
  for(int k=0;k<n;k++)for(int h=0;h<3;h++)v[k][h]=(p[k][h]-prev[k][h])/dt;
 }
}
