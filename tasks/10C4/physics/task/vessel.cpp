// Nodal mass strings. SI units. Gauss-Seidel distance/bending constraints,
// screened node collisions and a force limited grip on the captured band.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(double s)const{return{x*s,y*s,z*s};}
 double n2()const{return x*x+y*y+z*z;}
 V lim(double a)const{return n2()>a*a?*this*(a/sqrt(n2())):*this;}
};
constexpr int N=25,H=65536;
#include "contacts.hpp"
#include "workers.hpp"
inline int key(int x,int y,int z){return ((unsigned)x*73856093u^(unsigned)y*19349663u^(unsigned)z*83492791u)&(H-1);}
#include "neighbors.hpp"
#include "stripes.hpp"
#include "free_rods.hpp"
extern "C" void vessel(int n,V* x,V* v,V* goal,double* grip,double* env,double hydration,double film,double dt,double now,double* out,double* fork,double* link,double* stat,double* radii){
 int count=n*N;
 // The coupled contact pass preserves input order within each region.
 // After that, each rod owns its nodes, reactions and friction flags.
 struct Scratch {
   Team<6> lanes;
   Stripes stripe;
   vector<V> forecast;
   vector<int> region[Lanes::size],all;
   vector<V> old,peg,reaction;
   vector<unsigned char> friction;
   vector<double> bend;
   struct Load { double pin[10],steel[10],work_z,moment_y; };
   vector<Load> loads;
   struct alignas(64) Impulses { vector<double> normal[12]; } by_lane[Team<6>::size];
 };
 static thread_local Scratch local;
 auto &cache=local;
 auto &old=cache.old;
 auto &friction=cache.friction;
 if(int(cache.bend.size())<count){
   cache.bend.resize(count);
   for(int k=0;k<n;k++)for(int j=1;j<N-1;j++){
     // The old dependent recurrence used scalar libm. Do not allow
     // the independent table fill to substitute a vector approximation.
     volatile double phase=23.71*k+.77*j;
     cache.bend[k*N+j]=sin(phase);
   }
 }
 old.assign(x,x+count);
 if(n<1||n>65534/N)throw length_error("strand count");
 friction.assign(count,false);
 double l=(.246+.017*hydration)/24, rad=.00092+.00048*hydration;
 const bool wind=fork[7]>0;
 const double mass=(wind?fork[9]:.350+.456*hydration)/count;
 V shaft[12],axis[12],base={fork[0],fork[1],fork[2]};
 auto &peg=cache.peg; auto &reaction=cache.reaction;
 if(wind){
    cache.loads.assign(n,Scratch::Load{});
    peg.resize(n);reaction.assign(n,V{});
    // Preserve the original reciprocal then product for all prong angles.
    volatile double unit_turn=1./fork[7];
    for(int u=0;u<int(fork[7]);u++){
       double a=fork[3]+(6.283185307179586*u)*unit_turn;
       axis[u]={cos(a),sin(a),0};shaft[u]=base+axis[u]*fork[4];
    }
 }
 for(int i=0;i<count;i++){
    int k=i/N,j=i%N; double* a=env+10*k;
    V d=x[i]-V{a[0],a[1],a[2]};
    bool wet=a[5]>0 && d.z<a[5] && d.x*d.x+d.y*d.y<a[3]*a[3];
    V g={0,0,wet?-1.9:-9.81};
    double swirl=a[6];
    V flow={a[7]-d.y*swirl,a[8]+d.x*swirl,a[9]};
    if(wet){
       double f=now*7+43*d.x+93*d.y+.02*k;
       flow=flow+V{.057*cos(f),.053*sin(f),.044*sin(f*1.7)}*hydration;
    }
    double drag=(wet?10.0:(d.z<.005?54.:5.));
    if(swirl!=0)drag=22.;
    // No angular flow in a serving plate. The moving steel is the
    // sole driver of the winding. Viscous drag increases at the dish.
    if(a[4]<.035)drag=d.z<.009?85.:8.;
    if(grip[k]<0)drag=1.7;
    if(grip[k]>0&&abs(j-12-int(grip[k]/32)+16)<=fmod(grip[k],32.)){
       V acc=((goal[i]-x[i])*8200.-v[i]*153.+V{0,0,9.81}).lim(72.);
       g=g+acc;drag=1.2;
       out[0]+=sqrt(acc.n2())*mass;
       out[1]+=mass*dt*(acc.x*v[i].x+acc.y*v[i].y+acc.z*v[i].z);
    }
    v[i]=(v[i]+(g+flow*drag)*dt)*(1./(1+drag*dt));
    x[i]=x[i]+v[i]*dt;
 }
 // Contact can start ONLY inside the surface envelope of a real
 // tine. The collar squeezes the wet winding, with bounded static
 // friction in the rotating contact frame. No lot or node is preselected.
 if(wind){
    int caught=0,available=0;
    for(int k=0;k<n;k++){
       caught+=(link[8*k]>0);
       available+=env[k*10+4]==.065;
    }
    for(int k=0;k<n;k++){
       double *c=link+8*k;
       V *p=x+k*N;
       grip[k]=0;
       if(!c[0] && fork[10] && caught<96 && env[k*10+4]==.065){
          double best=1e10;
          for(int j=0;j<N;j++){
             if(available>100 && fork[4]>.036 && (j<5||j>19))continue;
             V y=p[j]-base;
             double R=fork[5]+radii[k*N+j];
             if(y.z< -R||y.z>fork[6]+R || abs(sqrt(y.x*y.x+y.y*y.y)-fork[4])>R)continue;
             for(int u=0;u<int(fork[7]);u++){
                V d=p[j]-shaft[u];
                double z=clamp(d.z,0.,fork[6]);
                d.z-=z;
                double r2=d.n2();
                if(r2>R*R || r2<1.e-16)continue;
                double score=abs(j-12)+r2*10000.;
                if(score>=best)continue;
                best=score;
                // At the bottom of the rounded end the pan reaction
                // prevents a winding bedding beneath the tip.
                d.z=max(d.z,-.00040);
                if(d.n2()<1e-16)continue;
                d=d*(1./sqrt(d.n2()));
                if(d.z<-.13){double f=sqrt((1.-.13*.13)/(d.x*d.x+d.y*d.y+1e-20));d={d.x*f,d.y*f,-.13};}
                c[0]=u+1;c[1]=j;
                c[2]=d.x*axis[u].x+d.y*axis[u].y;
                c[3]=-d.x*axis[u].y+d.y*axis[u].x;
                c[4]=d.z;c[5]=z;c[7]=sqrt(r2)-R;
             }
          }
          // A last loose winding can meet the steel between samples.
          // Seat its nearest material node only on real span contact.
          if(!c[0] && available<=100){
             for(int j=0;j<N-1;j++){
                double R=fork[5]+max(radii[k*N+j],radii[k*N+j+1]);
                for(int u=0;u<int(fork[7]);u++){
                   double t;
                   V d=closest(p[j]-shaft[u],p[j+1]-shaft[u],fork[6],t);
                   double l=sqrt(d.n2());
                   if(l<1.e-10 || l>R+.000041)continue;
                   int node=j+(t>.5);
                   double travel=min(t,1.-t)*sqrt((p[j+1]-p[j]).n2());
                   if(travel>=best)continue;
                   best=travel;
                   double z=clamp(p[j].z+(p[j+1].z-p[j].z)*t-shaft[u].z,0.,fork[6]);
                   d.z=max(d.z,-.00040);
                   d=d*(1./sqrt(d.n2()+1.e-20));
                   c[0]=u+1;c[1]=node;
                   c[2]=dot(d,axis[u]);c[3]=-d.x*axis[u].y+d.y*axis[u].x;
                   c[4]=d.z;c[5]=z;c[7]=l-R;
                }
             }
          }
          if(c[0]){++caught;stat[8]++;}
       }
       if(!c[0])continue;
       int u=int(c[0])-1,j=int(c[1]);
       V t=axis[u],normal={c[2]*t.x-c[3]*t.y,c[2]*t.y+c[3]*t.x,c[4]};
       peg[k]=shaft[u]+normal*(fork[5]+radii[k*N+j])+V{0,0,c[5]};
       grip[k]=-1-j;
    }

 }
 // Averaged cross-section per sample in the crowded bundle.
 double spacing=.0020+.00445*hydration;
 // Increase effective volume only for coated strands as they stack.
 double cell=spacing+.0011*film;
 cache.stripe.visit(cache.lanes,n,x,.5/cell,[&](int i,int j,V& point){
       double sep=env[i/N*10+4]<.035?cell:spacing;
       V r=point-x[j]; double q=r.n2();
       if(q<sep*sep&&q>1e-16){
           if(r.z>.0003)friction[i]=true;
           if(r.z<-.0003)friction[j]=true;
           V f=r*(.37*(sep/sqrt(q)-1));
           if(env[i/N*10+4]<.035){
              V slip=(point-old[i])-(x[j]-old[j]);
              double vn=(slip.x*r.x+slip.y*r.y+slip.z*r.z)/q;
              f=f-(slip-r*vn).lim(sqrt(f.n2())*.95)*(.41*film);
           }
           x[j]=x[j]-f;point=point+f;
       }
 });
 // Resolve the gripping node within the length solve. Reaction comes
 // from the accumulated constraint impulse, with slip on overload.
 const int iterations=(wind&&fork[2]<1.26)?12:5;
 volatile double reciprocal=1./dt;
 const double impulse_scale=mass*reciprocal;
 cache.lanes.run([&,impulse_scale,hydration,film,l,rad,dt,mass,wind,iterations](int lane){
   int first=n*lane/Team<6>::size,last=n*(lane+1)/Team<6>::size;
   auto &impulses=cache.by_lane[lane];
   for(int it=0;it<iterations;it++)impulses.normal[it].clear();
   for(int k=first;k<last;k++){
     if(k+4<=last){
       bool free=true;
       for(int u=k;u<k+4;++u)free=free&&grip[u]>=0.&&env[10*u+4]>=.035;
       if(free){
         double bend=.23*pow(1.-hydration,2)+.0025*(1.-.38*film);
         FreeRods::advance(x+k*N,env+10*k,cache.bend.data()+k*N,hydration,bend,l,rad,impulse_scale,impulses);
         k+=3;continue;
       }
     }
     double *stat=wind?cache.loads[k].pin:nullptr;
     for(int it=0;it<iterations;it++){
     V* p=x+k*N;double* a=env+k*10;
     int pin=grip[k]<0?-1-int(grip[k]):-1;
     if(it>=5 && pin<0)break;
     if(pin>=0 && it==0){reaction[k]=peg[k]-p[pin];p[pin]=peg[k];}
     // Hydrated gluten relaxes under curvature. Vary the wet
     // compliance along individual strands, preserving the dry modulus.
     double bend=.23*pow(1.-hydration,2)+.0025*(1.-.38*film);
     if(pin>=0) bend=.006+.003*cos(k*7.13);
     for(int j=1;j<N-1;j++){
       V b=(p[j-1]+p[j+1]-p[j]*2.)*(bend*(1.+.24*hydration*cache.bend[k*N+j]));
       p[j]=p[j]+b; p[j-1]=p[j-1]-b*.5; p[j+1]=p[j+1]-b*.5;
     }
     for(int m=1;m<N;m++){
       int j=(it%2)?N-m:m;
       V r=p[j]-p[j-1];V f=r*(.5-.5*l/sqrt(1.e-17+r.n2()));
       p[j]=p[j]-f;p[j-1]=p[j-1]+f;
     }
     for(int j=0;j<N;j++){
       V& q=p[j];double dx=q.x-a[0],dy=q.y-a[1],r=sqrt(dx*dx+dy*dy);
       if(a[3]>0 && q.z<a[2]+a[4] && r>a[3]-rad){
         double factor=(a[3]-rad)/r;
         q.x=a[0]+dx*factor;q.y=a[1]+dy*factor;
       }
       double z=a[2]+(a[4]<.035?radii[k*N+j]:rad);
       if(a[4]<.035&&r>.048){
          constexpr double rr[]={.048,.057,.070,.079,.093,.112,.128};
          constexpr double zz[]={0.,.001,.006,.013,.023,.027,.028};
          int m=0;while(m<5&&r>rr[m+1])m++;
          double slope=(zz[m+1]-zz[m])/(rr[m+1]-rr[m]);
          z+=zz[m]+(r-rr[m])*slope;
          if(q.z<z){
             double dr=(z-q.z)*slope/(1+slope*slope);
             q.x-=dx*dr/r;q.y-=dy*dr/r;z-=dr*slope;
             friction[k*N+j]=true;
          }
       }
       if(q.z<z){impulses.normal[it].push_back((z-q.z)*impulse_scale);q.z=z;}
     }
     if(pin>=0){
        reaction[k]=reaction[k]+(peg[k]-p[pin]);
        p[pin]=peg[k];
        if(it+1==iterations){
           V F=reaction[k]*(mass/(dt*dt));
           double size=sqrt(F.n2());
           if(size>fork[8]){
              p[pin]=p[pin]-reaction[k]*(1.-fork[8]/size);
              link[8*k]=0.;grip[k]=0.;stat[7]++;
              F=F.lim(fork[8]);size=fork[8];
           }
           V arm=p[pin]-base;
           link[8*k+6]=size;
           stat[0]+=size;
           V move=p[pin]-old[k*N+pin];
           stat[1]=F.x*move.x+F.y*move.y;
           cache.loads[k].work_z=F.z*move.z;
           stat[2]=max(stat[2],size);
           stat[3]+=F.x;stat[4]+=F.y;stat[5]+=F.z;
           stat[6]=arm.x*F.y;
           cache.loads[k].moment_y=arm.y*F.x;
        }
     }
   }
 }
 for(int i=first*N;i<last*N;i++){
   v[i]=((x[i]-old[i])*(1./dt)).lim(2.3);
   if(env[(i/N)*10+4]<.035 && (friction[i] || x[i].z<=env[(i/N)*10+2]+radii[i]+.0001)){
       // Limited static friction from actual support. Leave the
       // vertical solve free when settling against another layer.
       if(grip[i/N]>=0 && v[i].n2()<.0025){
          v[i]=V{0,0,0};x[i]=old[i];
       }else if(grip[i/N]>=0 || -1-int(grip[i/N])!=i%N){
          v[i].x*=.24;v[i].y*=.24;
       }
   }
   if(x[i].z<env[(i/N)*10+2]+rad+.0001){v[i].x*=.61;v[i].y*=.61;}
 }
 if(wind){
    double span=fork[4]+.020;
    for(int k=first;k<last;k++){
       V* p=x+k*N;
       bool near=false;
       for(int j=0;j<N;j++){
           V q=p[j]-base;
           if(abs(q.x)<span && abs(q.y)<span && q.z>-.020 && q.z<fork[6]+.020){near=true;break;}
       }
       if(!near)continue;
       int tine=int(link[8*k])-1,pin=tine<0?-1:int(link[8*k+1]);
       V before[N];copy_n(p,N,before);
       prongs(p,radii+k*N,pin,tine,shaft,fork,dt,mass,cache.loads[k].steel);
       for(int j=0;j<N;j++){
           V &vel=v[k*N+j];
           vel=(vel+(p[j]-before[j])*(1./dt)).lim(2.3);
       }
    }
 }
 });
 // Replay support impulses in iteration, strand and node order. The pin
 // and steel terms also have separate, ordered phases in the serial solve.
 volatile double support=out[2];
 for(int it=0;it<iterations;it++)
   for(auto &lane:cache.by_lane)
     for(double J:lane.normal[it])support+=J;
 out[2]=support;
 if(wind){
   for(auto &load:cache.loads){
     for(int j:{0,3,4,5,7})stat[j]+=load.pin[j];
     // Preserve the serial binary sums (including the incoming substep).
     volatile double axial=stat[1]+load.work_z;
     volatile double turn=stat[6]+load.pin[6];
     stat[1]=load.pin[1]+axial;
     stat[6]=turn-load.moment_y;
     stat[2]=max(stat[2],load.pin[2]);
   }
   for(auto &load:cache.loads)for(int j:{3,4,5,9})stat[j]+=load.steel[j];
 }
}
