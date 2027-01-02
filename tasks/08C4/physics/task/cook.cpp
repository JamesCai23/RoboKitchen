#include <immintrin.h>
// 08C4. SI mechanics, grams for the material balances, degC for temperatures.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
using namespace std;
constexpr double h=1./240,g=9.81,pi=M_PI;
struct V {
 double x=0,y=0,z=0;
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(double a)const{return{x*a,y*a,z*a};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 double norm()const{return sqrt(dot(*this));}
 V limit(double m)const{double n=norm();return n>m?*this*(m/n):*this;}
 V rot(double c,double s)const{return{c*x+s*z,y,c*z-s*x};}
};
double sat(double x){return clamp(x,0.,1.);}
enum {WOK,DISH,BASKET,PAN,KETTLE,PORK,VEG,AROMA,MIX,SPOON,SOY,REST,CHILLI,WATER,OIL,SPAT,NV};
enum {BOIL,STARCH,BEAN,SWEET,DILUTE,FAT,NL};
enum {MEAT,EGG,PEA,CORN,SPROUT,CARROT,PEPPER,GINGER,GARLIC};
struct Vessel {
 V pos,vel;double ang,omega,R,H,flat,tare;
 double fluid[NL],T,mixed,paste,load,support,work; V F;double torque,grip,contact,flow;
 double vol() const{return fluid[BOIL]+fluid[STARCH]*1.8+fluid[BEAN]/1.16+fluid[SWEET]/1.20+fluid[DILUTE]+fluid[FAT]/.92;}
 double fill()const{double m=0;for(double x:fluid)m+=x;return m;}
 double cosA,sinA;
 V local(V v)const{return (v-pos).rot(cosA,-sinA);}
 V world(V p)const{return pos+p.rot(cosA,sinA);}
 double floor(double r)const{double d=max(0.,(r-flat)/(R-flat));return H*d*d;}
 double radius(double z)const{return flat+(R-flat)*sqrt(sat(z/H));}
 double level(double ml)const{
   double lo=0,hi=H;for(int j=0;j<16;j++){double z=.5*(lo+hi),d=radius(z)-flat;
   if(pi*z*(flat*flat+4./3*flat*d+.5*d*d)*1e6>ml)hi=z;else lo=z;}return (lo+hi)*.5;
 }
};
struct Node {
 V p,v;double r0,m0,type,id,owner,surf,core,water,loss,brown,set,oil,coat,touch,press,lift,heat,wet,r;
 double mass()const{return m0+water-loss+oil+coat;}
};
struct Drop {V p,v;double f[NL],temp,mix,paste,from,mass;};
struct Link {int a,b;double rest,stiff;bool fracture,broken;};
struct Metrics {
 double steam,runoff,heatJ,boilJ,shear,fractures,impact,scrape,sizzle,pour,absorb,gel,soak,hot,toss,high,err,drained,spilt,wok_in,hit,stirred,steamP,steamV,steamK,steamN,steamS,clumps,dist,drink,immersion,tipforce;
};
struct Goal {V p;double angle,enabled;};
static_assert(sizeof(Node)==25*8 && sizeof(Vessel)==33*8 && sizeof(Drop)==17*8 && sizeof(Metrics)==32*8);
Vessel *v;Node *n;Metrics *m;Goal *go;int N;
vector<Link> links;vector<Drop> drops;
V prevp[4096]; double weight[4104],supported[4096],temps[4096],film[NL],lost[NL],panHeat=22,waterHeat=22;
int cells[4096];
static bool paddedValid=false;
// Event energy or transferred momentum and first spatial moment along the counter.
// Wall impact J, liquid arrival g m/s, mixing work J, fracture count.
double audio[12];
void emit(int slot,double value,double x){
 audio[2*slot]+=value;audio[2*slot+1]+=x*value;
}
extern "C" void events(double *out){copy(audio,audio+12,out);}
bool asleep[NV];int mode;
// Two equal-capacity layers of ceramic in dish-local coordinates. The
// footprint follows the curved wall metric and is normalized to the tare.
// Buffers are owned by Kitchen, just like the node and vessel arrays.
namespace dish {
 constexpr int M=101,L=M*M;
 constexpr double dx=.004, cp=840., rho=2380., lambda=1.45, htc=420.;
 struct Trace { double time,impulse,x,y,heat,drag,total; };
 static_assert(sizeof(Trace)==7*sizeof(double));
 Trace *log;
 double *front,*back,*area,*cap,*dose,*budget;
 double load[4096],thick;
 extern "C" void ceramic(double *grid,Trace *contacts,double *account){
   front=grid;back=grid+L;area=grid+2*L;cap=grid+3*L;dose=grid+4*L;
   log=contacts;budget=account;
   const Vessel &b=v[DISH];
   double sum=0;
   for(int i=0;i<L;i++){
     front[i]=back[i]=b.T;
     double r=dx*hypot(i%M-M/2,i/M-M/2);
     double slope=2*b.H*max(0.,min(r,b.R)-b.flat)/pow(b.R-b.flat,2);
     area[i]=r<=b.R+.003?dx*dx*sqrt(1+slope*slope):0;
     sum+=area[i];
   }
   thick=b.tare/(rho*sum);
   for(int i=0;i<L;i++)cap[i]=.5*b.tare*cp*area[i]/sum;
 }
 // Sum the normal constraint reactions across iterations, then exchange
 // once per actual 1/240 s contact. Merely entering the vessel does nothing.
 void contact(int i){
   Node &a=n[i];Vessel &b=v[DISH];
   V p=b.local(a.p);
   double r=hypot(p.x,p.y),slope=2*b.H*max(0.,min(r,b.R)-b.flat)/pow(b.R-b.flat,2);
   double rc=min(b.R,r+a.r*slope/hypot(1.,slope));
   double x=p.x*rc/max(1e-12,r),y=p.y*rc/max(1e-12,r);
   double X=x/dx+M/2,Y=y/dx+M/2;
   int k=int(Y)*M+int(X);
   X-=int(X);Y-=int(Y);
   Trace &t=log[i];
   t.time+=h;t.impulse+=load[i]*h;t.x=x;t.y=y;
   // Effective wet patch area, limited by the food cross section and
   // by the projected cell. Surface capacity matches thermal() below.
   double patch=pi*a.r*a.r*.34*pow(load[i]/(load[i]+weight[i]*g),2./3.);
   double Cs=.34*a.mass()*(a.type==MEAT?3.22:(a.type==EGG?2.85:3.74));
   for(int j=0;j<4;j++){
     int l=k+(j&1)+(j>>1)*M;
     if(!cap[l])continue;
     double coverage=(j&1?X:1-X)*(j&2?Y:1-Y);
     double G=htc*min(patch*coverage,area[l]);
     double q=G*h*(a.surf-front[l])/(1+G*h*(1/Cs+1/cap[l]));
     a.surf-=q/Cs;front[l]+=q/cap[l];
     t.heat+=q;t.total+=q;dose[l]+=q;budget[0]+=q;
   }
 }
 // Conservative face fluxes and ambient loss. Preserve a hot footprint
 // when a contact slides or lifts away, including after unloading.
 void advance(double dt){
   if(budget[0]==0)return;
   double stored=0;
   for(int i=0;i<L;i++)if(cap[i]){
     double q=dt*2*lambda*area[i]/thick*(front[i]-back[i]);
     front[i]-=q/cap[i];back[i]+=q/cap[i];
     for(double *T:{front,back}){
       for(int j:{i+1,i+M})if(cap[j]){
         double flux=.5*lambda*thick*dt*(T[i]-T[j]);
         T[i]-=flux/cap[i];T[j]+=flux/cap[j];
       }
       double out=dt*8*area[i]*(T[i]-22);
       T[i]-=out/cap[i];budget[1]+=out;
       stored+=cap[i]*(T[i]-22);
     }
   }
   budget[2]=stored;
   v[DISH].T=22+stored/(v[DISH].tare*cp);
 }
}
// During free relaxation resolve static friction with a tangential spring.
// The sliding bounds are unchanged. Store only relative shear (m) for
// compressed contacts, never world positions or a whole-piece velocity.
namespace shear {
 bool enabled;
 struct Contact {
   V strain;
   double travel=0;
   V traction(V normal,V delta,double penetration,double mu){
     travel+=penetration;
     V s=strain+delta;
     // Share the spring response across the nine loaded-dish sweeps.
     return ((s-normal*s.dot(normal))*(1./9.)).limit(mu*penetration);
   }
   V next(V normal,V delta,double mu)const{
     V s=strain+delta;
     return (s-normal*s.dot(normal)).limit(mu*travel);
   }
 };
 struct Neighbour {int id; V strain;};
 vector<Neighbour> prior[4096];
 vector<Contact> pairState;
 Contact ceramic[4096];
 V axis[4096],surfaceStep[4096];
 void reset(bool track){
   enabled=track;
   for(int i=0;i<N;i++){prior[i].clear();ceramic[i]={};}
 }
}
bool plateSupport[4096];
extern "C" void create(Vessel* bowls,Node* nodes,Metrics* stats,int count,int trial){
 // Reset contacts at the start of each independent trial, including an empty serving dish.
 fill(plateSupport,plateSupport+4096,false);
 paddedValid=false;v=bowls;n=nodes;m=stats;N=count;mode=trial;links.clear();drops.clear();panHeat=waterHeat=22;
 fill(film,film+NL,0);fill(lost,lost+NL,0);fill(asleep,asleep+NV,false);
 shear::reset(false);
 for(int j=0;j<NV;j++){v[j].cosA=1;v[j].sinA=0;}
 for(int i=0;i<N;i++){
   Node &a=n[i]; a.r=a.r0;
   for(int k=1;k<=3 && i>=k && a.id==n[i-k].id;k++){
     double l=(a.p-n[i-k].p).norm();
     if(a.type==MEAT && k!=1)continue;
     links.push_back({i,i-k,l,k==1?.96:(a.type==EGG?.33:.51),a.type==MEAT,false});
   }
 }
}
extern "C" int readflow(Drop *d,double *out){
 if(d && !drops.empty())memcpy(d,drops.data(),sizeof(Drop)*drops.size());
 copy(film,film+NL,out);copy(lost,lost+NL,out+NL);return int(drops.size());
}
int key(V p){return int(floor(p.x*43))+64*int(floor(p.y*43))+2048*int(floor(p.z*43));}
void integrate(int j,double base){
 Vessel &b=v[j];Goal &u=go[j];double kg=b.tare+.001*b.fill();
 double payload=b.load*.001;kg+=payload;
 double I=kg*(.48*b.R*b.R+.25*b.H*b.H+.0006);
 V acc=(u.p-b.pos)*1320.-b.vel*67.;
 double tau=(u.angle-b.ang)*1170.-b.omega*62.;
 b.grip=u.enabled;
 V G={0,0,-kg*g};
 b.F=u.enabled?((acc*kg-G).limit(j==SPAT?28:78)):V{};
 b.torque=u.enabled?clamp(I*tau,-5.,5.):0;
 b.vel=b.vel+(b.F+G)*(h/kg);b.omega+=b.torque*h/I;
 b.work+=(b.F.dot(b.vel)+b.torque*b.omega)*h;
 b.ang+=b.omega*h;b.pos=b.pos+b.vel*h;b.support=0;
 if(b.pos.z<=base && b.vel.z<=0){
   b.support=-kg*b.vel.z/h;b.vel.z=0;b.pos.z=base;
   b.vel.x*=.64;b.vel.y*=.64;b.omega*=.6;
 }
 b.cosA=cos(b.ang);b.sinA=sin(b.ang);b.contact=b.flow=0;
}
// Unilateral curved wall contact and moving wall friction.
void wall(Node &a,int o,int i,int iter){
 Vessel &b=v[o];V x=b.local(a.p);
 // Reject points above the flat centre before evaluating the curved wall.
 if(x.z<=b.H && x.z>a.r && x.x*x.x+x.y*x.y<b.flat*b.flat)return;
 // Keep the entire over-rim region eligible for the release test below.
 double radial2=x.x*x.x+x.y*x.y;
 if(x.z<=b.H && radial2<b.R*b.R && x.z>a.r){
   double upper=max(0.,(radial2-b.flat*b.flat)/(2*b.flat));
   double s=b.H/((b.R-b.flat)*(b.R-b.flat));
   if(x.z>upper*upper*s+a.r*(1+2*upper*s)+1.e-10)return;
 }
 // Inside the flat patch slope and height are exactly zero. Stay clear
 // of both the rim and the roundoff boundary of the radial comparison.
 bool centre=x.z<=b.H && radial2<b.flat*b.flat-1.e-14;
 double d=centre?b.flat:hypot(x.x,x.y),r=a.r,z=b.floor(min(d,b.R));
 double slope=2*b.H*max(0.,min(d,b.R)-b.flat)/pow(b.R-b.flat,2);
 double nz=1./sqrt(1+slope*slope);
 double pen=r-(x.z-z-max(0.,d-b.R)*slope)*nz;
 if(x.z>b.H && d>b.R-r && fabs(b.ang)>1.12){
   if(d>b.R || x.z>b.H+r*.6){a.owner=-1;return;}
 }
 if(x.z>b.H+r && d>b.R && !iter){a.owner=-1;return;}
 if(pen<0 || x.z>b.H+r)return;
 V normal=V{-x.x/max(d,1e-8)*slope,-x.y/max(d,1e-8)*slope,1}.rot(b.cosA,b.sinA)*nz;
 V arm=a.p-b.pos, surface=b.vel+V{arm.z,0,-arm.x}*b.omega;
 V rel=a.p-prevp[i]-surface*h;
 V slip=rel-normal*rel.dot(normal);
 double mu=(a.oil>0?.16:.32);
 V drag=slip.limit(mu*pen);
 if(o==DISH && shear::enabled){
   shear::axis[i]=normal;shear::surfaceStep[i]=surface*h;
   drag=shear::ceramic[i].traction(normal,rel,pen,mu);
 }
 a.p=a.p+normal*pen-drag;
 double force=pen*weight[i]/(h*h);
 b.contact+=force*normal.z;a.press+=force;a.touch=1;
 if(o==DISH){
   dish::load[i]+=force;
   if(!iter){
     double before=slip.norm()/h,after=max(0.,before-mu*pen/h);
     if(shear::enabled)after=(slip-drag).norm()/h;
     dish::log[i].drag+=.5*weight[i]*max(0.,before*before-after*after);
   }
 }
 if(!iter && -rel.dot(normal)>.0015){
   double e=weight[i]*pow(rel.dot(normal)/h,2)*.5;
   m->impact+=e;emit(0,e,a.p.x);
 }
}
V toolReaction;
void blade(Node &a,int i,int it){
 Vessel &b=v[SPAT];V x=b.local(a.p);
 if(abs(x.y)>.050 || abs(x.x)>.030 || abs(x.z-.018)>.035)return;
 bool serving=a.owner==DISH;
 V q=serving?x-V{clamp(x.x,-.0015,.007),clamp(x.y,-.033,.033),clamp(x.z,0.,.036)}:
              x-V{clamp(x.x,-.012,.012),clamp(x.y,-.033,.033),clamp(x.z,0.,.029)};
 double d=q.norm(),pen=a.r+.004-d;if(pen<=0||d<1.e-9)return;
 V norm=q.rot(b.cosA,b.sinA)*(1/d),dp=norm*(pen*.78);
 V slip=(a.p-prevp[i])-b.vel*h;slip=slip-norm*slip.dot(norm);
 dp=dp-slip.limit(.64*pen);a.p=a.p+dp;
 V f=dp*(weight[i]/(h*h));a.press+=f.norm();
 toolReaction=toolReaction-f;m->scrape+=abs(f.dot(slip));m->hit+=f.norm()*h;
 if(a.type==EGG && b.vel.z>.025 && dp.z>0 && b.pos.z<1.122){a.lift+=dp.z;m->toss+=weight[i]*dp.z;m->high=max(m->high,a.p.z-v[WOK].pos.z);}
}
// Membership in the receiving dish does not imply support. Connect the
// last contact manifold to the ceramic via compressed contacts and bonds.
int root[4096];
int findroot(int a){while(root[a]!=a){root[a]=root[root[a]];a=root[a];}return a;}
void bindPair(int a,int b){int x=findroot(a),y=findroot(b);if(x!=y)root[x]=y;}
extern "C" void plate_mask(unsigned char *o){for(int i=0;i<N;++i)o[i]=plateSupport[i];}
int active[4096],na;struct Pair{int a,b;};vector<Pair> pairs;
extern "C" void restore(double *data,int reading){
 // Only at the resting dish, after every in-flight liquid parcel arrived.
 int k=0;
 for(auto &l:links){if(reading)l.broken=data[k]!=0;else data[k]=l.broken;++k;}
 for(int i=0;i<NL;i++){if(reading){film[i]=data[k];lost[i]=data[k+1];}else{data[k]=film[i];data[k+1]=lost[i];}k+=2;}
 if(reading){panHeat=data[k];waterHeat=data[k+1];}
 else{data[k]=panHeat;data[k+1]=waterHeat;}
}
double *ext=nullptr;
extern "C" void external(double *a){
 // Detaching the lift ends manipulation. Start with unloaded springs
 // and resolve the subsequent passive motion with contact history.
 shear::reset(!a && ext);
 ext=a;
}
extern "C" void clumps(int *ids){
 for(int i=0;i<N;i++)root[i]=i;
 for(auto &l:links)if(!l.broken)bindPair(l.a,l.b);
 for(int i=0;i<N;i++)ids[i]=findroot(i);
}

// Build cell runs in the original insertion order. Each cell is scanned
// once per neighbouring cell, with an exact radius test on surviving pairs.
struct Bucket {double x[4100],y[4100],z[4100],r[4100];int id[4096];} points;
static int hist[65537],beginCell[65536],orderCell[4096],nt;
struct Constraint {int a,b;double rest,scale;};
static Constraint chain[12288];
struct Lane { int a[4],b[4]; double rest[4],scale[4]; };
static Lane lanes[12288];
// Ragged independent chains: batch 4 Gauss-Seidel sweeps without ever
// reordering dependent constraints. Same arithmetic and iteration count.
static int prepare(int nc){
 int count=0, cursor=0;
 while(cursor<nc){
   // Interleave four independent SIMD batches. Preserve the original
   // constraint order inside every chain, including long bending links.
   int first[16],last[16],width=0;
   for(int q=0;q<16;q++){
     first[q]=cursor;
     while(cursor<nc && n[chain[first[q]].a].id==n[chain[cursor].a].id)++cursor;
     last[q]=cursor;width=max(width,last[q]-first[q]);
   }
   for(int t=0;t<width;t++)for(int g=0;g<16;g+=4){
    if(first[g]+t>=last[g] && first[g+1]+t>=last[g+1] &&
       first[g+2]+t>=last[g+2] && first[g+3]+t>=last[g+3])continue;
    auto &l=lanes[count++];
    for(int q=0;q<4;q++){
      if(first[g+q]+t<last[g+q]){
       auto &r=chain[first[g+q]+t];l.a[q]=r.a;l.b[q]=r.b;l.rest[q]=r.rest;l.scale[q]=r.scale;
      }else{l.a[q]=N;l.b[q]=N+1;l.rest[q]=1;l.scale[q]=0;}
    }
   }
 }
 return count;
}
static int first[4097];
static Pair unsorted[4096*128];
static void buildNeighbours(double margin){
 nt=0;
 for(int k=0;k<na;k++){
  int id=active[k], c=key(n[id].p)&65535;
  if(!hist[c])orderCell[nt++]=c;
  hist[c]++;cells[id]=c;first[id]=0;
 }
 int off=0;
 for(int k=0;k<nt;k++){int c=orderCell[k]; off+=hist[c];beginCell[c]=hist[c]=off;}
 for(int k=0;k<na;k++){
  int id=active[k];auto &a=n[id];int u=--beginCell[cells[id]];
  points.x[u]=a.p.x;points.y[u]=a.p.y;points.z[u]=a.p.z;points.r[u]=a.r;points.id[u]=id;
 }
 // Bucket-major traversal. Reject distant cells before the exact test,
 // then stably scatter to the same Gauss-Seidel order as the linked lists.
 int total=0;
 for(int k=0;k<nt;k++){
  int c=orderCell[k],start=beginCell[c],end=hist[c];
  for(int z=-2048;z<=2048;z+=2048)for(int y=-64;y<=64;y+=64)for(int x=-1;x<=1;x++){
   int b=(c+x+y+z)&65535, stop=hist[b];if(!stop)continue;
   for(int u=start;u<end;u++){
    int id=points.id[u];if(id<=points.id[stop-1])continue;
    auto X=_mm256_set1_pd(points.x[u]),Y=_mm256_set1_pd(points.y[u]),Z=_mm256_set1_pd(points.z[u]),R=_mm256_set1_pd(points.r[u]);
    for(int l=beginCell[b];l<stop;l+=4){
     auto dx=X-_mm256_loadu_pd(points.x+l),dy=Y-_mm256_loadu_pd(points.y+l),dz=Z-_mm256_loadu_pd(points.z+l);
     auto r=R+_mm256_loadu_pd(points.r+l)+_mm256_set1_pd(margin);
     int bits=_mm256_movemask_pd(_mm256_cmp_pd(dx*dx+dy*dy+dz*dz,r*r,_CMP_LT_OQ));
     while(bits){
      int t=l+__builtin_ctz(bits);bits&=bits-1;
      if(t>=stop)break;
      int j=points.id[t];if(j>=id || (id==j+1 && n[id].id==n[j].id && n[id].type!=MEAT))continue;
      if(total==4096*128)abort();
      first[id]++;unsorted[total++]={id,j};
     }
    }
   }
  }
 }
 pairs.resize(total);off=0;
 for(int k=0;k<na;k++){int j=active[k];int next=off+first[j];first[j]=off;off=next;}
 for(int t=0;t<total;t++){auto it=unsorted[t];pairs[first[it.a]++]=it;}
 for(int k=0;k<nt;k++)hist[orderCell[k]]=0;
}
// For slow motion keep a conservative Verlet list. Nothing about the
// current contact manifold is reused. Even the order of pairs depends on
// current-cell crossings and is reconstructed before the constraint sweep.
static void neighbours(){
 constexpr double pad=.0028;
 static int prior[4096],count,cell[4096];
 static double radius[4096];
 static V origin[4096];
 static vector<Pair> padded;
 bool same=paddedValid && count==na, slow=true;
 for(int k=0;k<na;++k){
   int i=active[k];auto &a=n[i];
   slow &= a.v.dot(a.v)<.29*.29 && a.r<=.0084;
   if(same){
     V d=a.p-origin[i];double allow=pad*.5-max(0.,a.r-radius[i]);
     same=prior[k]==i && allow>0 && d.dot(d)<allow*allow;
   }
 }
 if(!same){
   paddedValid=slow;
   if(!slow){buildNeighbours(.003);return;}
   // For this batch 2*8.4 + 3 + 2.8 mm is below one 1/43 m cell.
   buildNeighbours(.003+pad+1e-12);
   padded.swap(pairs);count=na;
   for(int k=0;k<na;++k){
     int i=prior[k]=active[k];origin[i]=n[i].p;radius[i]=n[i].r;
   }
 }
 for(int k=0;k<na;++k){int i=active[k];cell[i]=key(n[i].p);}
 pairs.clear();pairs.reserve(padded.size());
 int row=-1,first=0;long prev=0;
 auto order=[](int i){return cell[i]*4096L-i;};
 for(auto p:padded){
   auto &a=n[p.a],&b=n[p.b];V d=a.p-b.p;
   double r=a.r+b.r+.003;
   if(d.dot(d)>=r*r)continue;
   long code=order(p.b);
   if(row!=p.a){first=pairs.size();row=p.a;prev=code;}
   int j=pairs.size();pairs.push_back(p);
   if(code<prev){
     while(j>first && code<order(pairs[j-1].b)){pairs[j]=pairs[j-1];--j;}
     pairs[j]=p;
   }else prev=code;
 }
}
#include "contacts.hpp"
void mechanics(bool init,int &wokLanes){
 na=0;toolReaction={};
 for(int i=0;i<N;i++){
   Node &a=n[i];int o=a.owner;
   if(o>=0 && asleep[o])continue;
   dish::load[i]=0;
   a.touch=a.press=0;active[na++]=i;prevp[i]=a.p;weight[i]=a.mass()*.001;
   if(ext && o==DISH && ext[7*i+3]>0.){
     double *q=ext+7*i;
     V target={q[0],q[1],q[2]};
     V drive=((target-a.p)*1950.-a.v*67.+V{0.,0.,g}).limit(54.);
     V force=drive*(q[3]*weight[i]);
     q[4]=max(q[4],force.norm());q[6]+=force.norm()*h;
     a.v=a.v+force*(h/weight[i]);q[5]+=force.dot(a.v)*h;
   }
   a.v.z-=g*h;
   a.v=a.v*((o==BASKET && v[PAN].fill()>100)?.86:.993);
   a.p=a.p+a.v*h;
   if(o<0){
     for(int j:{WOK,DISH}){
       Vessel &b=v[j];V x=b.local(a.p);
       if(abs(b.ang)<.1 && hypot(x.x,x.y)<b.R-a.r*.2 && x.z<=b.H+a.r && x.z>-.005){a.owner=j;break;}
     }
     if(a.owner<0 && a.p.z<.914+a.r){if(o==-1)m->spilt+=a.mass();a.owner=-2;a.p.z=.914+a.r;a.v={};}
   }
 }
 if(!na)return;
 neighbours();
 bool onDish=false,inWok=false,allWok=na==N;
 for(int i=0;i<N;++i){
   if(n[i].owner==DISH){onDish=true;root[i]=i;}
   inWok|=n[i].owner==WOK;
   allWok&=n[i].owner==WOK;
 }
 // Resolve the loaded pile more tightly against gravity. Keep advancing
 // every section even at very small velocities and after fixtures withdraw.
 const int iterations=v[DISH].load>0 ? 9:4;
 // Nonbreaking links have fixed compliance for all projections of a substep.
 // With every section awake in the wok, non-fracturing link order and
 // compliance depend only on topology and hydration. Water uptake happens
 // after the 12 mechanical substeps. Reuse only their SIMD layout and
 // coefficients, never positions, pairs, impulses or a projection result.
 int lanesN=wokLanes;
 if(!allWok || lanesN<0){
   int nc=0;
   for(auto &l:links){
     Node &a=n[l.a], &b=n[l.b];int o=a.owner;
     if(l.broken || l.fracture || (o>=0&&asleep[o]&&b.owner==o))continue;
     if(onDish && o==DISH && b.owner==DISH)bindPair(l.a,l.b);
     double soft=a.type==EGG?sat(a.water/a.m0):0;
     chain[nc++]={l.a,l.b,l.rest*(1+.09*soft),.5*l.stiff*(l.a-l.b>1 ? 1-.95*soft : 1.)};
   }
   lanesN=prepare(nc);
   wokLanes=allWok?lanesN:-1;
 }
 // The neighbour list changes every substep. Match by both node indices.
 // Use the ordered scalar projections for these history-bearing pairs.
 const bool remember=onDish && shear::enabled;
 if(remember){
   shear::pairState.assign(pairs.size(),{});
   for(size_t j=0;j<pairs.size();j++){
     auto t=pairs[j];
     for(auto &q:shear::prior[t.a])if(q.id==t.b){shear::pairState[j].strain=q.strain;break;}
   }
 }
 const bool batched=!remember && pairs.size()>1024;
 if(batched)contacts::prepare(onDish);
 using contacts::point;
 point[N]={{},0.};point[N+1]={{1,0,0},0.};
 for(int j=0;j<na;j++){int i=active[j];point[i]={n[i].p,n[i].press};}
 for(int it=0;it<iterations;it++){
   for(Link &l:links){
     if(!l.fracture)break; // all pork nodes are first
     if(l.broken)continue;
     Node &a=n[l.a],&b=n[l.b];int o=a.owner;
     if(o>=0 && asleep[o] && b.owner==o)continue;
     V r=a.p-b.p;double d=r.norm();if(d<1e-9)continue;
     if(onDish && o==DISH && b.owner==DISH)bindPair(l.a,l.b);
     double stretch=d-l.rest;
     if(l.fracture && !init && o==WOK && (((a.press+b.press>.24 && m->hit>0.00001) && (a.p-v[SPAT].pos).norm()<.078) || (stretch>.0026 && a.set>.1))){
       l.broken=true;m->fractures++;emit(3,1.,a.p.x);continue;
     }
     double k=l.stiff;
     if(a.type==EGG){double soft=sat(a.water/a.m0);
       if(l.a-l.b>1)k*=1-.95*soft;
       stretch=d-l.rest*(1+.09*soft);
     }
     V u=r*(.5*k*stretch/d);a.p=a.p-u;b.p=b.p+u;
     point[l.a].p=a.p;point[l.b].p=b.p;
   }
   contacts::sweep(lanesN);
   if(batched)contacts::project(onDish,inWok && it==3);
   else for(size_t j=0;j<pairs.size();j++){
     Pair t=pairs[j];
     Node &a=n[t.a],&b=n[t.b];V &pa=point[t.a].p, &pb=point[t.b].p;V r=pa-pb;double d2=r.dot(r),rr=a.r+b.r;
     if(d2>=rr*rr || d2<1e-15)continue;
     if(onDish && a.owner==DISH && b.owner==DISH && root[t.a]!=root[t.b])bindPair(t.a,t.b);
     double d=sqrt(d2),p=rr-d;V u=r*(1/d);
     V slip=(pa-prevp[t.a])-(pb-prevp[t.b]);slip=slip-u*slip.dot(u);
     V drag=slip.limit(.18*p);
     if(remember && a.owner==DISH && b.owner==DISH)
       drag=shear::pairState[j].traction(u,slip,p,.18);
     V fix=u*(p*.96)-drag;
     double f=weight[t.b]/(weight[t.a]+weight[t.b]);pa=pa+fix*f;pb=pb-fix*(1-f);
     double force=p*f*weight[t.a]/(h*h);
     a.press+=force;b.press+=force;
     if(it==3 && a.owner==WOK && b.owner==WOK){
       double transfer=.025*(a.surf-b.surf)*min(weight[t.a],weight[t.b]);
       a.surf-=transfer/weight[t.a];b.surf+=transfer/weight[t.b];
       double oil=.025*(a.oil/a.m0-b.oil/b.m0)*min(a.m0,b.m0);a.oil-=oil;b.oil+=oil;
       double flow=.05*(a.coat/a.m0-b.coat/b.m0)*min(a.m0,b.m0);a.coat-=flow;b.coat+=flow;
     }
   }
   for(int k=0;k<na;k++){
     int i=active[k];Node &a=n[i];int o=a.owner;
     a.p=point[i].p;if(batched)a.press=point[i].pressure;
     // The paddle rotates about y only. Reject outside the same slab
     // before doing the transform. No changes to the contact projection.
     if((o==WOK||o==DISH) && v[SPAT].grip && abs(a.p.y-v[SPAT].pos.y)<=.050)blade(a,i,it);
     if(o>=0)wall(a,o,i,it);
     if(it+1<iterations)point[i]={a.p,a.press};
   }
 }
 for(int k=0;k<na;k++){
   int i=active[k];Node &a=n[i];a.v=((a.p-prevp[i])*(.984/h)).limit(2.7);
   if(!init && dish::load[i]>0) dish::contact(i);
   if(a.owner==-2)a.v={};
   // No sleep velocity or branch for the plate. Wall friction, contact
   // friction and the same dissipative integrator act down to zero slip.
 }
 if(remember){
   // Integrate the converged relative displacement once per 1/240 s.
   // A lost normal reaction discards the spring. Never support in tension.
   for(int i=0;i<N;i++){
     shear::prior[i].clear();
     auto &c=shear::ceramic[i];
     if(c.travel>0){
       V step=n[i].p-prevp[i]-shear::surfaceStep[i];
       c={c.next(shear::axis[i],step,n[i].oil>0?.16:.32)};
     }else c={};
   }
   for(size_t j=0;j<pairs.size();j++){
     auto &c=shear::pairState[j];if(c.travel<=0)continue;
     auto [a,b]=pairs[j];V r=n[a].p-n[b].p;
     V step=(n[a].p-prevp[a])-(n[b].p-prevp[b]);
     shear::prior[a].push_back({b,c.next(r*(1./max(1e-9,r.norm())),step,.18)});
   }
 }
 if(onDish){
   bool anchored[4096]={};
   for(int i=0;i<N;++i)if(n[i].owner==DISH&&dish::load[i]>0)anchored[findroot(i)]=true;
   for(int i=0;i<N;++i)plateSupport[i]=(n[i].owner==DISH&&anchored[findroot(i)]);
 }
 V T=toolReaction.limit(25);v[SPAT].vel=v[SPAT].vel+T*(h/v[SPAT].tare);
 m->tipforce=max(m->tipforce,T.norm());
}
// Free-surface reservoir -> flow at low rim -> ballistic material -> receiver.
void liquids(){
 for(int j=0;j<NV;j++){
   Vessel &b=v[j];if(b.fill()<1e-8 || fabs(b.ang)<.15)continue;
   double s=fabs(b.sinA),sgn=b.ang>0?1:-1;
   double head=b.level(b.vol())-b.H+b.R*s/max(.16,b.cosA)*.72;
   if(head<=0)continue;
   double rate=(j==KETTLE?390:(j==CHILLI?65:(j==MIX?123:(j==BASKET?520:62))));
   double dm=min(b.fill(),rate*h*sat(head/.016)), frac=dm/b.fill();Drop d{};
   if(dm<1e-10)continue;
   d.from=j;d.p=b.world({sgn*b.R,.001*sin(142*b.fill()),b.H});
   d.v=b.vel+V{sgn*.093,.005*cos(b.fill()),-.22};
   d.temp=(j==WOK ? panHeat : b.T);d.paste=b.paste;d.mix=b.mixed;d.mass=dm;
   if(j==WOK){
     audio[8]+=dm;audio[9]+=dm*d.temp;audio[10]+=dm*b.T;
     audio[11]=max(audio[11],abs(d.temp-panHeat));
   }
   for(int q=0;q<NL;q++){d.f[q]=b.fluid[q]*frac;b.fluid[q]-=d.f[q];}
   drops.push_back(d);b.flow+=dm;
 }
 // Capillary hold-up on emergence, then discharge through the perforations.
 if(mode!=1 && v[BASKET].load>0 && v[BASKET].pos.z-v[PAN].pos.z>.055 && v[BASKET].pos.z-v[PAN].pos.z<.060 && v[BASKET].vel.z>.1 && v[PAN].fluid[0]>200 && m->runoff==0){
    m->runoff=.027*v[PAN].fluid[0];v[PAN].fluid[0]-=m->runoff;v[BASKET].fluid[0]+=m->runoff;v[BASKET].T=v[PAN].T;
 }
 if(mode!=1 && v[BASKET].fluid[0]>0 && v[BASKET].pos.z>v[PAN].pos.z+.060){
   Drop d{};d.temp=v[BASKET].T;d.from=BASKET;d.mass=d.f[0]=min(v[BASKET].fluid[0],h*(8+3.2*v[BASKET].fluid[0]));
   v[BASKET].fluid[0]-=d.mass;
   d.p=v[BASKET].pos+V{.046*sin(d.mass*118),.056*cos(d.mass*45),-.002};d.v.z=-.16;drops.push_back(d);
 }
 for(int i=int(drops.size())-1;i>=0;--i){
   Drop &d=drops[i];d.v.z-=g*h;d.p=d.p+d.v*h;
   int dest=-1;
   for(int j:{WOK,MIX,BASKET,DISH,PAN}){
     if(j==PAN && d.from!=BASKET)continue;
     Vessel &b=v[j];if(j==d.from || fabs(b.ang)>.05)continue;
     V x=b.local(d.p);double r=hypot(x.x,x.y);
     if(r>b.R || x.z<-.02 || x.z>b.H+.005)continue;
     double top=max(b.floor(r),b.level(b.vol()));
     if(j==BASKET)top=max(top,.052);
     if(j==WOK && b.load>0)top=max(top,.006+.000035*b.load);
     if(x.z<=top){dest=j;break;}
   }
   if(dest<0 && d.p.z>.915)continue;
   if(dest>=0){
     if(dest==BASKET && mode!=1)dest=PAN;
     Vessel &b=v[dest];double now=b.fill();
     if(dest!=WOK)b.T+=(d.temp-b.T)*d.mass/(d.mass+now);
     if(dest==WOK){
       panHeat+=(d.temp-panHeat)*d.mass/(d.mass+now+1);m->wok_in+=d.mass;
       if(d.from==SPOON)m->clumps+=d.mass;
     }
     for(int q=0;q<NL;q++)b.fluid[q]+=d.f[q];
     if(d.from==MIX){b.paste=max(b.paste,d.paste);b.mixed=max(b.mixed,d.mix);}
     m->pour+=d.mass*d.v.norm();emit(1,d.mass*d.v.norm(),d.p.x);
   } else for(int q=0;q<NL;q++)lost[q]+=d.f[q];
   drops[i]=drops.back();drops.pop_back();
 }
 Vessel &b=v[MIX],&s=v[SPOON];V x=b.local(s.pos);
 double depth=b.level(b.vol()), speed=s.vel.norm();
 if(hypot(x.x,x.y)<b.R && x.z<depth+.004 && x.z>-.003 && b.fill()>0){
   double drag=min(.95,speed*(.28+2*b.fluid[STARCH]/b.fill()));
   double ds=speed*h;m->shear+=drag*ds;emit(2,drag*ds,s.pos.x);s.vel=s.vel*(1-drag*h/(max(.01,speed)*s.tare));
   if(b.fluid[BEAN]>10 && b.fluid[BEAN]<22 && b.fluid[STARCH]>3)b.paste+=(1-b.paste)*ds*12;
   if(b.fluid[DILUTE]>20 && b.fluid[SWEET]>60)b.mixed+=(1-b.mixed)*ds*10;
   m->stirred+=ds;
 }
}
void thermal(double power,double kettle,double dt){
 Vessel &w=v[WOK],&k=v[KETTLE],&p=v[mode==1?BASKET:PAN];
 double heat=power*sat(1-hypot(w.pos.x+.235,w.pos.y-.179)*7)*sat(1-(w.pos.z-.967)*15);
 double net=heat*sat((193-w.T)/42)-2.8*(w.T-22),cap=504*w.tare;
 m->heatJ+=dt*(net+2.8*(w.T-22));
 double Qk=kettle*sat(1-(k.pos.z-.923)*18);
 double ck=(4.18*k.fill()+160);
 m->boilJ+=Qk*dt;k.T+=(Qk-1.6*(k.T-22))*dt/ck;
 if(k.T>100){double vap=min(k.fluid[0],(k.T-100)*ck/2256);k.fluid[0]-=vap;m->steamK+=vap;m->steam+=vap;k.T=100;}
 double bath=p.fluid[0],cb=4.18*bath+45,qb=-.9*(p.T-22);
 if(v[BASKET].load>0 && bath>25 && v[BASKET].pos.z-v[PAN].pos.z<.05){m->soak+=dt;m->immersion+=max(0.,p.T-55)*dt;}
 if(w.load>20)m->hot+=dt;
 double free=w.fill(),avail=free-w.fluid[FAT],surfCap=free*3.55;
 double filmQ=0;
 if(free>0.0001){
   double contact=(w.T-panHeat)*min(14.,free*2.);
   net-=contact;filmQ+=contact;
   double gelRate=sat((panHeat-60)/18)*w.paste*w.mixed*pow(sat(205./max(1.,avail)),3);
   m->gel+=(1-m->gel)*gelRate*dt*1.25;
 }
 const double waterLevel=(bath>5 ? p.level((bath+300)*1.25):0);
 for(int i=0;i<N;i++){
   Node &a=n[i];int o=a.owner;
   double mass=a.mass(),cp=mass*(a.type==MEAT?3.22:(a.type==EGG?2.85:3.74));
   double dQ=(22-a.surf)*mass*.001,dm=0;
   if(o==BASKET && bath>5 && v[BASKET].pos.z-v[PAN].pos.z<.05){
     double area=sat((waterLevel+.02-a.p.z+v[BASKET].pos.z)/.025);
     double qt=(p.T-a.surf)*mass*.23*(.15+.85*area);dQ+=qt;qb-=qt;
     double uptake=min(p.fluid[0],max(0.,1.05*a.m0-a.water)*sat((a.core-47)/20)*dt*.009*(.5+.5*area));
     p.fluid[0]-=uptake;a.water+=uptake;m->absorb+=uptake;
     a.r=a.r0*(1+.28*a.water/a.m0);
   }
   if(o==WOK){
     double ht=w.local(a.p).z-w.floor(hypot(a.p.x-w.pos.x,a.p.y-w.pos.y));
     double ratio=exp(-max(0.,ht-a.r)*43.);
     double K=(.006+.014*ratio+.015*a.touch)*(a.type==MEAT?1:.80);
     double temp=w.T-(1-ratio)*max(0.,w.T-92)*.75;
     double q=(temp-a.surf)*mass*K;
     net-=q;dQ+=q;a.heat+=q*dt;
     double wet=sat(avail/30);
     if(free>.0001){
       double x=(panHeat-a.surf)*mass*.018*wet;filmQ-=x;dQ+=x;
       double mix=.14+min(.8,a.v.norm()*3);
       double da=min(w.fluid[FAT],max(0.,.10*mass-a.oil)*dt*mix*.65*ratio);
       a.oil+=da;w.fluid[FAT]-=da;
       if(avail>1e-5){
         double take=min(avail,max(0.,.23*mass-a.coat)*dt*mix*m->gel*1.8*(.18+.82*ratio));
         a.coat+=take;
         for(int q=0;q<FAT;q++){double part=w.fluid[q]*take/avail;w.fluid[q]-=part;film[q]+=part;}
         avail-=take;
       }
     }
     double limit=(a.type==MEAT?.21:(a.type==EGG?.065:.14))*a.m0;
     dm=min(max(0.,limit-a.loss),max(0.,a.surf-81.)*.000049*mass*dt*sat((limit-a.loss)/(.07*a.m0)));
     a.loss+=dm;m->steam+=dm;dQ-=2256*dm/dt;m->sizzle+=dm;
     if(a.type==MEAT)m->steamP+=dm;else if(a.type==EGG)m->steamN+=dm;else m->steamV+=dm;
     a.brown+=(1-a.brown)*dt*.015*sat((a.surf-101)/28)*sat(a.loss/(.115*a.m0))*(.4+.6*ratio);
     a.wet=sat((a.oil+a.coat)/(.08*mass));
   }
   // Evaporative core plateau: wet internal interfaces transfer surplus heat
   // outward by vapour diffusion, with a moisture-dependent conductance.
   double conduct=a.type==EGG?.09:.031;
   double inner=(a.surf-a.core)*cp*conduct;
   if(a.core>94 && inner>0)inner*=.045+.955*sat((100-a.core)/6);
   if(a.core>96 && o==WOK){
     double dv=min(max(0.,(.32*a.m0-a.loss)),max(0.,inner)*dt*.88/2256);
     a.loss+=dv;m->steam+=dv;m->sizzle+=dv;
     if(a.type==MEAT)m->steamP+=dv;else if(a.type==EGG)m->steamN+=dv;else m->steamV+=dv;
     a.core-=2256*dv/(.66*cp);
   }
   a.surf+=dt*(dQ-inner)/(.34*cp);a.core+=dt*inner/(.66*cp);
   double rate=(a.type==MEAT?.05:(a.type==EGG?.015:.0034));
   a.set+=(1-a.set)*rate*sat((a.core-54)/19)*dt;
   if(a.type==MEAT)a.r=a.r0*(1-.09*a.set-.11*a.loss/a.m0);
 }
 p.T+=dt*qb/cb;
 w.T+=dt*net/cap;
 if(free>.0001){
   panHeat+=dt*filmQ/surfCap;
   if(panHeat>100 && w.fluid[0]+w.fluid[DILUTE]>.01){
     double dv=min(w.fluid[0]+w.fluid[DILUTE],(panHeat-100)*surfCap/2256);
     double x=min(dv,w.fluid[0]);w.fluid[0]-=x;w.fluid[DILUTE]-=dv-x;
     m->steam+=dv;m->steamS+=dv;panHeat-=dv*2256/surfCap;m->sizzle+=dv;
   }
 }
 m->drink=panHeat;
 dish::advance(dt);
}
void loads(){
 for(int j=0;j<NV;j++)v[j].load=0;
 for(int i=0;i<N;i++)if(n[i].owner>=0 && (n[i].owner!=DISH||plateSupport[i]))v[int(n[i].owner)].load+=n[i].mass();
 if(v[BASKET].pos.z<=v[PAN].pos.z+.0081)v[PAN].load+=v[BASKET].tare*1000+v[BASKET].load+v[BASKET].fill();
}
extern "C" void step(Goal *targets,double *bases,double power,double kettle,int times,int init,int freeze){
 go=targets;fill(audio,audio+12,0.);m->impact=m->scrape=m->sizzle=m->pour=m->tipforce=0;
 for(int i=0;i<N;i++){
   double total=dish::log[i].total;
   dish::log[i]={0,0,0,0,0,0,total};
 }
 for(int j=0;j<NV;j++)asleep[j]=bool(freeze&(1<<j));
 int wokLanes=-1;
 for(int tick=0;tick<12;tick++){
   loads();
   for(int j=0;j<NV;j++)integrate(j,bases[j]);
   mechanics(init,wokLanes);
   if(!init)liquids();
 }
 if(!init)for(int k=0;k<times;k++)thermal(power,kettle,.05);
 loads();
}
extern "C" int inspect(double *res){
 double worst=0,sum=0,bad=0,stretched=0,vmax=0,under=1,deep=0;
 int bonded=0;
 for(int i=0;i<N;i++){
  Node &a=n[i];vmax=max(vmax,a.v.norm());under=min(under,a.p.z-a.r-.914);
  for(int j=0;j<i;j++){
   Node &b=n[j];if(a.id==b.id && i-j==1 && a.type!=MEAT)continue;
   V dv=a.p-b.p;double rr=a.r+b.r;if(dv.dot(dv)>=rr*rr)continue;double pen=rr-dv.norm();worst=max(worst,pen);
   if(pen>0)sum+=pen;
   if(pen>.001)bad++;
  }
 }
 for(auto &l:links)if(!l.broken && l.a==l.b+1){
    bonded+=l.fracture;stretched=max(stretched,(n[l.a].p-n[l.b].p).norm()/l.rest);
 }
 double a[]={worst,sum,bad,vmax,under,stretched};
 copy(a,a+6,res);return bonded;
}
// Perspective-correct visibility on the centre sample in each 4x4 native block.
// The RTX image-plane depth gate is applied separately in the recorder.
extern "C" void raster(float *screen,int *face,float *t,int *part,int count,float* depth,float* temp,int* mask){
 for(int i=0;i<count;i++){
  int a=face[3*i],b=face[3*i+1],c=face[3*i+2];
  float *p=screen+3*a,*q=screen+3*b,*r=screen+3*c;
  if(min({p[2],q[2],r[2]})<.012f)continue;
  int x0=max(0,int(ceil(min({p[0],q[0],r[0]})))),x1=min(287,int(floor(max({p[0],q[0],r[0]}))));
  int y0=max(0,int(ceil(min({p[1],q[1],r[1]})))),y1=min(161,int(floor(max({p[1],q[1],r[1]}))));
  if(x0>x1||y0>y1)continue;
  float A=q[0]-p[0],B=r[0]-p[0],C=q[1]-p[1],D=r[1]-p[1],det=A*D-B*C;
  if(fabs(det)<1.e-9)continue;
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   int k=y*288+x;float u=((x-p[0])*D-(y-p[1])*B)/det,w=((y-p[1])*A-(x-p[0])*C)/det,vv=1-u-w;
   if(min({u,vv,w})<0)continue;
   u/=q[2];vv/=p[2];w/=r[2];float d=1/(u+vv+w);
   if(depth[k]<=d)continue;
   depth[k]=d;
   int owner=u>vv?(u>w?b:c):(vv>w?a:c);
   mask[k]=part[owner];
   // Food elements are cell-centred fields. Never interpolate across IDs.
   temp[k]=mask[k]>=1000 ? t[owner] : (u*t[b]+vv*t[a]+w*t[c])*d;
  }
 }
}


// Internal degrees of freedom within a DEM section. The DEM nodes carry all
// mass, torque transfer to the blade, enthalpy and material exchange. These
// overdamped fibres solve relative slip, extension and contact inside that
// moving frame. No second mass or pressure added to the section.
struct Fibre {
 double parent,t,first,last,rest,radius;
 V dry,curl,anchor;
 double width;
};
static_assert(sizeof(Fibre)==16*sizeof(double));
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V dir(V a){return a*(1./max(1e-9,a.norm()));}
// Minimal rotation between consecutive tangents. Carry the slack and the
// cross section together instead of pulling folds back to world-space axes.
V transport(V r,V from,V to){
 V w=cross(from,to);
 double d=1+from.dot(to);
 if(d<1e-6){
   V axis=dir(cross(from,abs(from.z)<.8?V{0,0,1}:V{1,0,0}));
   return axis*(2*r.dot(axis))-r;
 }
 return r+cross(w,r)+cross(w,cross(w,r))*(1./d);
}
int fkey(V a){return (int(floor(a.x*210))+128*int(floor(a.y*210))+16384*int(floor(a.z*210)))&524287;}
extern "C" void drape(Fibre *f,V *p,int count,int start,Node *n,Vessel *v){
 static int bin[524288+2],food[65536+2],foodNext[4096];
 struct Neighbour { V p; double r; };
 static Neighbour nearby[4096];
 struct Bend {double rest,pull,curve; int owner;};
 static vector<Bend> bend;
 bend.resize(count);
 static vector<int> older;
 static vector<V> tangent,preferred;
 older.resize(count);tangent.resize(count);preferred.resize(count);
 fill(food,food+65536,-1);
 for(int j=0;j<N;j++)if(n[j].type!=EGG){
  int cell=key(n[j].p)&65535;foodNext[j]=food[cell];food[cell]=j;
  nearby[j]={n[j].p,n[j].r*(n[j].type==MEAT?1.01:(n[j].type==PEA?1.09:.92))};
 }
 food[65536]=food[0];food[65537]=food[1];
 for(int l=0;l<count;l++){
   Fibre &a=f[l];Node &u=n[int(a.parent)],&w=n[int(a.parent)+1];
   V c=u.p+(w.p-u.p)*a.t;
   double wet=sat((u.water+w.water)/(u.m0+w.m0));
   double lube=sat(6*(u.oil+u.coat+w.oil+w.coat)/(u.m0+w.m0));
   double slip=wet*(.51+.49*sat(lube+2*(u.lift+w.lift)));
   int j=int(a.parent);
   V chord=w.p-u.p;
   V left=j && n[j-1].id==u.id ? u.p-n[j-1].p:chord;
   V right=j+2<N && n[j+2].id==w.id ? n[j+2].p-w.p:chord;
   V edge=dir(chord+left*(1-sat(a.t))+right*sat(a.t));
   if(!start){
     a.dry=transport(a.dry,tangent[l],edge);
     a.curl=transport(a.curl,tangent[l],edge);
   }
   V rest=a.dry*(1-.42*slip)+a.curl*slip;
   preferred[l]=c+rest.limit(.016)+V{0,0,-wet*.0031};
   a.width=a.radius*(1+.38*wet);
   if(start)p[l]=preferred[l];
   else {
    V advect=c-a.anchor;
    V carried=transport(p[l]-a.anchor,tangent[l],edge);
    // Viscous relative lag is bounded even when the wok tips rapidly.
    p[l]=c+carried-(advect*(.09+.10*lube)).limit(.003*wet);
    p[l]=p[l]+(preferred[l]-p[l])*(.62-.44*wet);
   }
   a.anchor=c;tangent[l]=edge;
   // The section state is immutable during all five projection passes.
   double hydration=sat(u.water/u.m0);
   bend[l]={a.rest*(1+.095*hydration),.24-.175*hydration,.20-.11*hydration,int(n[int(a.parent+(a.t>=.5))].owner)};
 }
 for(int it=0;it<5;it++){
  for(int l=0;l<count;l++){
   Fibre &a=f[l];const auto &law=bend[l];
   p[l]=p[l]+(preferred[l]-p[l])*law.pull;
   if(!a.first){
    V e=p[l]-p[l-1];double len=e.norm();
    double dl=len-law.rest;
    V dp=e*((dl>0?.475:.27)*dl/max(1e-9,len));
    p[l]=p[l]-dp;p[l-1]=p[l-1]+dp;
   }
   if(!a.first && !a.last){
    V curve=(p[l-1]+p[l+1])*.5-p[l];
    p[l]=p[l]+curve*law.curve;
   }
  }
  if(it==2 || it==4){
   // Independent filament separation and curved wall support. Particle
   // contacts are approximate between axial samples, as for the DEM.
   fill(bin,bin+524288+2,-1);
   for(int l=0;l<count;l++){
    Fibre &a=f[l];V &x=p[l];
    int owner=bend[l].owner;
    double rad=a.width;
    int c=fkey(x);
    // Most rows are empty. Fetch three consecutive bins together,
    // still resolving every occupied bin and filament in the same order.
    for(int z=-16384;z<=16384;z+=16384)for(int y=-128;y<=128;y+=128){
     const int *row=bin+((c+y+z-1)&524287);
     if((row[0]&row[1]&row[2])<0)continue;
     for(int dx=0;dx<3;dx++)for(int j=row[dx];j>=0;j=older[j]){
      V d=x-p[j];double r=rad+f[j].width+.0004;
      if(d.dot(d)<r*r){
       double len=max(d.norm(),1e-8);V dp=d*(.45*(r-len)/len);
       x=x+dp;p[j]=p[j]-dp;
      }
     }
    }
    older[l]=bin[c];bin[c]=l;
    if(c<2)bin[c+524288]=l;
    if(it==4 && (owner==WOK||owner==DISH)){
     int base=key(x);
     for(int z=-2048;z<=2048;z+=2048)for(int y=-64;y<=64;y+=64){
      const int *row=food+((base+y+z-1)&65535);
      if((row[0]&row[1]&row[2])<0)continue;
      for(int dx=0;dx<3;dx++)for(int j=row[dx];j>=0;j=foodNext[j]){
       V d=x-nearby[j].p;double allowed=rad+nearby[j].r;
       if(d.dot(d)<allowed*allowed)x=nearby[j].p+dir(d)*allowed;
      }
     }
    }
    if((owner==WOK||owner==DISH) && v[SPAT].grip){
     Vessel &b=v[SPAT];V q=b.local(x);
     V sep=q-V{clamp(q.x,-.009,.014),clamp(q.y,-.033,.033),clamp(q.z,0.,.031)};
     if(sep.norm()<rad+.004)x=b.world(q+dir(sep)*(rad+.004-sep.norm()));
    }
    if(owner>=0){
     Vessel &b=v[owner];V q=b.local(x);
     if(q.z>b.H+rad || (q.z>rad && q.x*q.x+q.y*q.y<b.flat*b.flat))continue;
     double d=hypot(q.x,q.y);
     if(d<b.R+.004 && q.z<=b.H+rad){
      double k=2*b.H*max(0.,d-b.flat)/pow(b.R-b.flat,2);
      V normal=dir({-k*q.x/max(d,1e-8),-k*q.y/max(d,1e-8),1});
      double pen=rad-(q.z-b.floor(d))*normal.z;
      if(pen>0)x=b.world(q+normal*pen);
     }
    }
   }
  }
 }
}
#include "skin.cpp"
