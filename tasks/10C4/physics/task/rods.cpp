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
#include "near_vector.hpp"
extern "C" void carbonara_plate_step(int n,V* x,V* v,V* goal,double* grip,double* env,double hydration,double film,double dt,double now,double* out,double* fork,double* link,double* stat,double* radii){
 int count=n*N;
 struct Cache {
   vector<V> old,peg,forecast;
   vector<int> lanes[Lanes::size];
   VectorVisits grids[Lanes::size];
   vector<int> all;
   vector<unsigned char> friction;
   vector<double> bend;
   Lanes workers;
   struct Reduction { double f[10],prong[10],normal; };
   vector<Reduction> forces;
 };
 static thread_local Cache storage;
 Cache &cache=storage;
 if(int(cache.bend.size())<count){
    cache.bend.resize(count);
    for(int k=0;k<n;k++)for(int j=1;j<N-1;j++)cache.bend[k*N+j]=sin(23.71*k+.77*j);
 }
 cache.forces.assign(n,Cache::Reduction{});
 vector<V> &old=cache.old;
 old.assign(x,x+count);
 vector<unsigned char> &friction=cache.friction;
 friction.assign(count,false);
 double l=(.246+.017*hydration)/24, rad=.00092+.00048*hydration;
 const bool wind=fork[7]>0;
 const double mass=(wind?fork[9]:.350+.456*hydration)/count;
 V shaft[12],axis[12],base={fork[0],fork[1],fork[2]};
 auto &peg=cache.peg;
 if(wind){
    peg.resize(n);
    for(int u=0;u<int(fork[7]);u++){
       double a=fork[3]+6.283185307179586*u/fork[7];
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
 // Detached nests occupy well-separated work areas. Process collisions in
 // original strand order within each region. Test both the predicted and
 // every corrected node against guarded planes. If any leaves its region,
 // replay this pass serially from the predictions, including all contacts.
 auto classify=[&](V p){
    return p.x<.2975 ? (p.y>.3005?0:2) : (p.y>.3005&&p.x<.570?1:3);
 };
 auto interior=[&](V p,int lane){
    if(lane==3)return p.x>.570+cell||(p.x>.2975+cell&&p.y<.3005-cell);
    if(lane==1&&p.x>=.570-cell)return false;
    return (lane%2?p.x>.2975+cell:p.x<.2975-cell) &&
           (lane>=2?p.y<.3005-cell:p.y>.3005+cell);
 };
 bool split=n==384;
 if(split){
    for(auto &which:cache.lanes)which.clear();
    for(int k=0;k<n;k++){
       int l=classify(x[k*N]);
       cache.lanes[l].push_back(k);
       if(!interior(x[k*N],l)){split=false;break;}
    }
    for(auto &which:cache.lanes)if(which.size()>size_t(n/2))split=false;
 }
 bool escaped[Lanes::size]={};
 auto contact_pass=[&](int lane){
 bool check=lane>=0;
 bool outside=false;
 if(!check&&int(cache.all.size())!=n){
    cache.all.resize(n);for(int k=0;k<n;k++)cache.all[k]=k;
 }
 const auto &group=check?cache.lanes[lane]:cache.all;
 if(check)for(int k:group)for(int i=k*N;i<k*N+N;i++)if(!interior(x[i],lane))outside=true;
 cache.grids[check?lane:0].visit(x,.5/cell,group,[&](int k){return env[10*k+4]<.035?cell:spacing;},
    [&](int i,int j,V& point,double sep){
       V r=point-x[j]; double q=r.n2();

       if(q<sep*sep&&q>1e-16){
           if(r.z>.0003)friction[i]=true;
           if(r.z<-.0003)friction[j]=true;
           V f=r*(.37*(sep/sqrt(q)-1));
           if(env[i/N*10+4]<.035){
              // Viscous shear within the egg film. Behind a loaded
              // strand the plate and lower layers resist lateral sliding.
              V slip=(point-old[i])-(x[j]-old[j]);
              double vn=(slip.x*r.x+slip.y*r.y+slip.z*r.z)/q;
              f=f-(slip-r*vn).lim(sqrt(f.n2())*.95)*(.41*film);
           }
           x[j]=x[j]-f;point=point+f;
           if(check&&(!interior(point,lane)||!interior(x[j],lane)))outside=true;
       }
 });
 if(check)escaped[lane]=outside;
 };
 if(split){
    cache.forecast.assign(x,x+count);
    cache.workers.run(contact_pass);
    split=none_of(escaped,escaped+Lanes::size,[](bool v){return v;});
    if(!split){
       copy_n(cache.forecast.data(),count,x);
       fill(friction.begin(),friction.end(),0);
    }
 }
 if(!split)contact_pass(-1);
 // Resolve the gripping node within the length solve. Reaction comes
 // from the accumulated constraint impulse, with slip on overload.
 const int iterations=(wind&&fork[2]<1.26)?12:5;
 // The preceding contact pass remains serial. From here until the
 // reduction all forces, friction flags and pins belong to a single rod.
 cache.workers.run([&](int lane){
   for(int k=n*lane/Lanes::size;k<n*(lane+1)/Lanes::size;k++){
     auto &force=cache.forces[k];
     double* stat=force.f;
     V reaction={};
     for(int it=0;it<iterations;it++){
     V* p=x+k*N;double* a=env+k*10;
     int pin=grip[k]<0?-1-int(grip[k]):-1;
     if(it>=5 && pin<0)break;
     if(pin>=0 && it==0){reaction=peg[k]-p[pin];p[pin]=peg[k];}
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
       if(q.z<z){force.normal+=(z-q.z)*mass/dt;q.z=z;}
     }
     if(pin>=0){
        reaction=reaction+(peg[k]-p[pin]);
        p[pin]=peg[k];
        if(it+1==iterations){
           V F=reaction*(mass/(dt*dt));
           double size=sqrt(F.n2());
           if(size>fork[8]){
              p[pin]=p[pin]-reaction*(1.-fork[8]/size);
              link[8*k]=0.;grip[k]=0.;stat[7]++;
              F=F.lim(fork[8]);size=fork[8];
           }
           V arm=p[pin]-base;
           link[8*k+6]=size;
           stat[0]+=size;
           V move=p[pin]-old[k*N+pin];
           stat[1]+=F.x*move.x+F.y*move.y+F.z*move.z;
           stat[2]=max(stat[2],size);
           stat[3]+=F.x;stat[4]+=F.y;stat[5]+=F.z;
           stat[6]+=arm.x*F.y-arm.y*F.x;
        }
     }
     }
 for(int i=k*N;i<(k+1)*N;i++){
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
       V* p=x+k*N;
       bool near=false;
       for(int j=0;j<N;j++){
           V q=p[j]-base;
           if(abs(q.x)<span && abs(q.y)<span && q.z>-.020 && q.z<fork[6]+.020){near=true;break;}
       }
       if(!near)continue;
       int tine=int(link[8*k])-1,pin=tine<0?-1:int(link[8*k+1]);
       V before[N];copy_n(p,N,before);
       prongs(p,radii+k*N,pin,tine,shaft,fork,dt,mass,force.prong);
       for(int j=0;j<N;j++){
           V &vel=v[k*N+j];
           vel=(vel+(p[j]-before[j])*(1./dt)).lim(2.3);
       }
    }
   }
 });
 for(const auto& force:cache.forces){
    out[2]+=force.normal;
    if(!wind)continue;
    for(int j:{0,1,3,4,5,6,7})stat[j]+=force.f[j];
    stat[2]=max(stat[2],force.f[2]);
 }
 if(wind)for(const auto& force:cache.forces)
    for(int j:{3,4,5,9})stat[j]+=force.prong[j];
}


#include "jaws.hpp"

// A cut face resting on the skillet displaces noodles above it. Broad phase
// uses cells in pan coordinates. Bodies on the fork or plates use other support.
extern "C" void bed(int n,V *x,V *v,double *env,int count,double *pieces,double rad){
 if(!count)return;
 int head[32*32],next[80];fill_n(head,1024,-1);
 double ox=pieces[0]-.36,oy=pieces[1]-.36;
 for(int i=0;i<count;i++){
   double* m=pieces+6*i;
   int h=int((m[0]-ox)*40)+32*int((m[1]-oy)*40);
   if(h<0||h>=1024)continue;
   next[i]=head[h];head[h]=i;
 }
 for(int i=0;i<n*N;i++){
   double* b=env+10*(i/N);
   if(b[4]!=.065 || x[i].z>b[2]+.026)continue;
   V &q=x[i];
   int a=int((q.x-ox)*40),e=int((q.y-oy)*40);
   if(a<=0||a>=31||e<=0||e>=31)continue;
   for(int j=a-1;j<=a+1;j++)for(int k=e-1;k<=e+1;k++){
     for(int m=head[j+32*k];m>=0;m=next[m]){
       double* p=pieces+6*m;
       double dx=q.x-p[0],dy=q.y-p[1];
       if(abs(dx*p[3]+dy*p[4])<p[5]+rad && abs(dy*p[3]-dx*p[4])<p[5]+rad && q.z<p[2]+rad){
          q.z=p[2]+rad;v[i].z=max(0.,v[i].z);
       }
     }
   }
 }
}

#include "plate.hpp"

#include "coating.hpp"
#include "food.hpp"
#include "substeps.hpp"
