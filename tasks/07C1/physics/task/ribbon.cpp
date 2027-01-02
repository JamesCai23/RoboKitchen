// Triangulated thin shell in world metres. Position based membrane and
// discrete curvature terms, vented blade hold, unilateral Coulomb contacts.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct V {
 double x,y,z;
 V operator+(V v) const{return {x+v.x,y+v.y,z+v.z};}
 V operator-(V v) const{return {x-v.x,y-v.y,z-v.z};}
 V operator*(double a) const{return {x*a,y*a,z*a};}
 double dot(V v) const{return x*v.x+y*v.y+z*v.z;}
 double len()const{return sqrt(dot(*this));}
};
struct Edge {double a,b,L;};
struct Bend {double i,a,b,c,u,v,w,k;};
struct Site {double face,x,y,W;};
struct Grip {double x,y;};
extern "C" void advance(int n,int ne,int nb,double dt,V* p,V* v,Edge* edges,Bend* bends,
                        double* f,double* uv,double* thick,double* wt,double* support,
                        double* load,double* stat,Site* site,Grip* hold,double* forces){
 const V pan={f[0],f[1],f[2]},panv={f[4],f[5],f[6]},blade={f[8],f[9],f[10]},plate={f[12],f[13],f[14]};
 const double cp=cos(f[3]),sp=sin(f[3]),cb=cos(f[11]),sb=sin(f[11]);
 const V U={cp,0,-sp},N={sp,0,cp},A={cb,0,-sb},B={sb,0,cb},Y={0,1,0};
 const double radius=f[15],mass=f[16],gel=f[17],tack=f[18],poor=f[19],gauge=f[20],heel=f[21],tip=f[22];
 const bool active=f[23],gripped=f[24];
 const int iters=20;
 vector<V> old(p,p+n);
 vector<double> dm(n),inv(n);
 vector<int> margin(n);
 double edgeW=0,weightHeld=0;
 fill(support,support+n,0.);
 fill(load,load+3,0.);
 fill(forces,forces+3*n,0.);
 for(int j:{0,1,2,9,10,11,12,15,16,17,18})stat[j]=0.;
 // Outer ligament fracture criterion uses only local peel work.
 for(int i=0;i<n;i++){
    dm[i]=wt[i]*mass;inv[i]=1/dm[i];margin[i]=uv[2*i]>.825;
    if(isfinite(hold[i].x))weightHeld+=wt[i];
    v[i].z-=9.81*dt;
    p[i]=p[i]+v[i]*dt;
    V r=p[i]-pan;
    double x=r.dot(U),y=r.y,h=r.dot(N),rad=sqrt(x*x+y*y);
    double floor=.004+thick[i]+max(0.,rad-.10894)*.943;
    bool lip=rad>.10894;
    auto &q=site[i];
    if(rad<.1282 && h>.0 && h<floor+.00018 && gel>.80 &&
       (!q.face || q.face*f[26]<0 || (lip && abs(q.face)==3))){
        q={f[26]*(lip?2.:1.),x,y,0};
        stat[lip?4:3]++;
    }
    if(!q.face || abs(q.face)>2)continue;
    bool ramp=abs(q.face)==2;
    double dh=max(0.,h-floor),dx=x-q.x,dy=y-q.y;
    double stretch=sqrt(dh*dh+.16*(dx*dx+dy*dy));
    double limit=ramp?.0018:.0013,peak=tack*wt[i]*(ramp?1.65:1.)*(margin[i]?poor:1.);
    double W=peak*pow(min(stretch,limit),2)/(2*limit);
    if(W>q.W){stat[5]+=W-q.W;if(ramp)stat[7]+=W-q.W;q.W=W;}
    if(margin[i])edgeW+=q.W;
    double k=peak/max(limit,stretch),kn=k/(1+k*dt*dt*inv[i]),kt=.16*k/(1+.16*k*dt*dt*inv[i]);
    V force=N*(-kn*dh)-(U*dx+Y*dy)*kt;
    p[i]=p[i]+force*(dt*dt*inv[i]);stat[0]+=force.len();stat[1]-=force.z;stat[12]+=force.x;
    if(ramp)stat[2]+=force.len();
    if(stretch>=limit){q.face=copysign(ramp?4.:3.,q.face);stat[6]++;if(ramp)stat[13]++;}
 }
 stat[14]=max(stat[14],edgeW);
 if(edgeW>f[25])stat[8]=38;
 // Bind mass weights and fracture topology once per native substep,
 // retaining both original Gauss-Seidel orders and all twenty sweeps.
 struct Link { int a,b; double target,denom; };
 struct Curve { int i,a,b,c; double u,v,w,scale,ua,vb,wc; };
 static thread_local vector<Link> links;
 static thread_local vector<Curve> curves;
 links.clear();curves.clear();links.reserve(ne);curves.reserve(nb);
 for(int j=0;j<ne;j++){
    auto e=edges[j];int a=e.a,b=e.b;
    if(stat[8] && margin[a]!=margin[b])continue;
    links.push_back({a,b,radius*e.L,inv[a]+inv[b]});
 }
 for(int j=0;j<nb;j++){
    auto r=bends[j];int i=r.i,a=r.a,b=r.b,c=r.c;
    if(stat[8] && (margin[i]!=margin[a] || margin[i]!=margin[b] || margin[i]!=margin[c]))continue;
    double norm=inv[i]+inv[a]*r.u*r.u+inv[b]*r.v*r.v+inv[c]*r.w*r.w;
    curves.push_back({i,a,b,c,r.u,r.v,r.w,r.k*gel/norm,r.u*inv[a],r.v*inv[b],r.w*inv[c]});
 }
 for(int k=0;k<iters;k++){
   for(int j=0,nl=int(links.size());j<nl;j++){
      const auto &e=links[k%2?nl-1-j:j];int a=e.a,b=e.b;
      V d=p[b]-p[a]; double dl=d.len();
      V t=d*((1.-e.target/max(1.e-10,dl))*.965/e.denom);
      p[a]=p[a]+t*inv[a];p[b]=p[b]-t*inv[b];
   }
   for(int j=0,nc=int(curves.size());j<nc;j++){
      const auto &r=curves[k%2?nc-1-j:j];int i=r.i,a=r.a,b=r.b,c=r.c;
      V d=(p[a]*r.u+p[b]*r.v+p[c]*r.w-p[i])*r.scale;
      p[i]=p[i]+d*inv[i];p[a]=p[a]-d*r.ua;p[b]=p[b]-d*r.vb;p[c]=p[c]-d*r.wc;
   }
   // The rolled rim can pass between two vertices. At the crest
   // project every spanning edge, distributing load with its barycentric
   // derivative. Off the outer bevel there is no infinite pan plane.
   if(sp<-.25){
     for(int j=0;j<ne;j++){
       int a=edges[j].a,b=edges[j].b;
       V x=p[a]-pan,y=p[b]-pan;
       double ua=x.dot(U),ub=y.dot(U);
       double ra=sqrt(ua*ua+x.y*x.y),rb=sqrt(ub*ub+y.y*y.y);
       const double crest=.1295;
       if((ra-crest)*(rb-crest)>=0)continue;
       double t=(crest-ra)/(rb-ra),w=1.-t;
       double pen=.02295+thick[a]*w+thick[b]*t-(x*w+y*t).dot(N);
       if(pen<=0 || pen>.029)continue;
       V loc=x*w+y*t;
       V radial=(U*loc.dot(U)+Y*loc.y)*(1./crest);
       // The tangent follows the chord as the sheet passes the lip.
       double slope=clamp((y-x).dot(N)/(rb-ra),-.3,.94);
       V normal=(N-radial*slope)*(1./sqrt(1+slope*slope));
       V speed=panv+V{loc.z,0,-loc.x}*f[7];
       V delta=(p[a]-old[a])*w+(p[b]-old[b])*t-speed*dt;
       V tangent=delta-normal*normal.dot(delta);
       double d=pen/sqrt(1+slope*slope);
       V force=(normal*d-tangent*min(1.,.29*d/max(1.e-10,tangent.len())))*(1./(w*w*inv[a]+t*t*inv[b]));
       p[a]=p[a]+force*(w*inv[a]);p[b]=p[b]+force*(t*inv[b]);
       load[0]+=force.len()/(dt*dt);stat[15]+=force.z/(dt*dt);stat[12]+=force.x/(dt*dt);
       forces[3*a]+=force.len()*w/(dt*dt);forces[3*b]+=force.len()*t/(dt*dt);
     }
   }
   for(int i=0;i<n;i++){
      double scale=dm[i]/(dt*dt);
      auto react=[&](V d){
         p[i]=p[i]+d;load[2]+=d.len()*scale;
         stat[9]+=d.x*scale;stat[10]+=d.z*scale;
         forces[3*i+2]+=d.len()*scale;
      };
      double reach=gauge+thick[i]+.000185;
      if(gripped && isfinite(hold[i].x)){
          V e=blade+A*hold[i].x+Y*hold[i].y+B*reach-p[i];
          // Limit suction and shear at the ports by their total pressure load.
          double maxd=2.6*wt[i]/(weightHeld*iters*scale);
          react(e*min(.72,maxd/max(1e-10,e.len())));
      }
      auto touch=[&](V normal,double depth,V speed,double mu,int id){
          V delta=p[i]-old[i]-speed*dt;
          V t=delta-normal*delta.dot(normal);
          V d=normal*depth-t*min(1.,mu*depth/max(1e-12,t.len()));
          p[i]=p[i]+d;
          forces[3*i+id-1]+=depth*scale;
          support[i]=id;
          if(id==1){stat[15]+=d.z*scale;stat[12]+=d.x*scale;}
          load[id-1]+=depth*scale;
      };
      V r=p[i]-pan;
      double x=r.dot(U),y=r.y,h=r.dot(N),rad=sqrt(x*x+y*y);
      if(rad<.12955 && h>-.01){
          double slope=rad>.10894 && rad<.1282?.943:0.;
          double factor=sqrt(1+slope*slope);
          double top=.004+.943*max(0.,min(.1282,rad)-.10894);
          double depth=(top-h)/factor+thick[i];
          V n=(N-(U*x+Y*y)*(slope/max(rad,1.e-8)))*(1/factor);
          if(depth>0){
              V vel=panv+V{r.z,0,-r.x}*f[7];
              touch(n,depth,vel,.29,1);
          }
      }
      r=p[i]-plate;rad=sqrt(r.x*r.x+r.y*r.y);
      if(rad<.1445){
         double slope=rad>.10692?.438:0.,factor=sqrt(1+slope*slope);
         double depth=(.005+slope*(min(.1426,rad)-.10692)-r.z)/factor+thick[i];
         if(depth>0)touch(V{-slope*r.x/max(1.e-9,rad),-slope*r.y/max(1.e-9,rad),1}*(1/factor),depth,{0,0,0},.53,2);
      }
      if(p[i].z<.927+thick[i]){p[i].z=.927+thick[i];support[i]=3;}
      if(active){
         r=p[i]-blade;
         double t=r.dot(A),gap=r.dot(B)-reach;
         if(t>heel-.008 && t<tip+.009 && abs(r.y)<.039 && gap<0 && gap>-.032){
             react(B*(-gap));stat[11]-=gap*scale;support[i]=4;
         }
      }
   }
 }
 for(int i=0;i<n;i++){
    v[i]=(p[i]-old[i])*(.992/dt);
    stat[16]=max(stat[16],v[i].len());
 }
 for(int j=0;j<ne;j++){
    int a=edges[j].a,b=edges[j].b;
    double eps=(p[a]-p[b]).len()/(edges[j].L*radius)-1.;
    stat[17]=max(stat[17],eps);stat[18]=min(stat[18],eps);
 }
}
