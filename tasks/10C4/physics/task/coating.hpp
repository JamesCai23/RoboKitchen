// Same 49 sections x 16 samples as wet.mesh. Transport, film redistribution
// and the analytic capsule test are per-strand, independent of the camera.
struct F3 { float x,y,z; };
static inline F3 packed(V a){return {float(a.x),float(a.y),float(a.z)};}
static inline V unit(V a){return a*(1./max(1.e-14,sqrt(a.n2())));}
constexpr int L=2*N-1,W=16;
struct Patterns {
 double grain[L],wobble[W],tint[W];
 explicit Patterns(int k=0){
    for(int i=0;i<L;i++)grain[i]=sin(.48*i+k*8.33+.87*sin(.32*i+k));
    for(int j=0;j<W;j++){
       double theta=j*6.283185307179586/W;
       wobble[j]=.12*cos(theta+k*7.62);
       tint[j]=.014*cos(k*1.83+theta);
    }
 }
};
// Evaluate the distance to both hemispheres, then the cylinder.
inline double clearance(V x,V y,const V *tips){
 constexpr double H=.077;
 V e=y-x;
 double best=1.e9;
 for(int u=0;u<12;u++){
    V a=x-tips[u];
    double p[3]={-(a.x*e.x+a.y*e.y)/(e.x*e.x+e.y*e.y+1e-20),
                  -dot(a,e)/(e.n2()+1e-20),-dot(a-V{0,0,H},e)/(e.n2()+1e-20)};
    for(double t:p)best=min(best,axis_gap(a+e*clamp(t,0.,1.),H).n2());
 }
 return sqrt(best)-.00195;
}
extern "C" void surface(int n,const V* rods,const double *radii,const double *coating,
 const double *jitter,const V* tool,const V* tips,double hydration,double span,int mode,
 F3* xyz,F3* normals,F3* colors,double* metrics) {
 static thread_local Lanes pool;
 static thread_local vector<Patterns> patterns;
 while(int(patterns.size())<n)patterns.emplace_back(int(patterns.size()));
 const auto* table=patterns.data();
 double ca[W],sa[W];
 for(int j=0;j<W;j++){double a=j*6.283185307179586/W;ca[j]=cos(a);sa[j]=sin(a);}
 double base=.00092+.00045*hydration,area=base*base;
 V core=V{.70,.36,.047}+V{.06,.116,.05}*hydration;
 pool.run([&](int lane){
  for(int k=n*lane/Lanes::size;k<n*(lane+1)/Lanes::size;k++){
   const V *p=rods+k*N;
   const double *r=radii+k*N,*c=coating+k*N;
   const auto& texture=table[k];
   bool near[N],any=false;
   V x[L],t[L],normal[L][W],q[L][W],v[N];
   double sat[L][W],radius[L][W],limit[L],cap[L];
   for(int i=0;i<N;i++){
      V d=p[i]-*tool;
      near[i]=mode&&sqrt(d.x*d.x+d.y*d.y)<span+.032&&d.z>-.039&&d.z<.112;
      any|=near[i];
      x[2*i]=p[i];
      v[i]=i==0?p[1]-p[0]:(i==N-1?p[i]-p[i-1]:((p[i+1]-p[i])+(p[i]-p[i-1]))*.5);
   }
   for(int i=0;i<N-1;i++){
      x[2*i+1]=(p[i]+p[i+1])*.5;
      if(!(near[i]||near[i+1]))x[2*i+1]=x[2*i+1]+(v[i]-v[i+1])*.125;
   }
   for(int i=0;i<L;i++)t[i]=unit(x[min(i+1,L-1)]-x[max(i-1,0)]);
   bool bound=mode==2&&any;
   if(bound)for(int i=0;i<L-1;i++)limit[i]=clearance(x[i],x[i+1],tips);
   V b=unit(cross(t[0],V{.001,1.,.001}));
   double lost=0.,weights=0.,sat_sum=0.,compression=0.;
   for(int i=0;i<L;i++){
      if(i)b=unit(b-t[i]*dot(b,t[i]));
      V e=cross(t[i],b);
      V g=(t[min(i+1,L-1)]-t[max(i-1,0)])*((i==0||i==L-1)?1.:.5);
      int left=i/2,right=(i+1)/2;
      double seal=1.-.5*(near[left]+near[right]);
      double excess=max(0.,.5*(r[left]*r[left]+r[right]*r[right])-area);
      double film=.5*(c[left]+c[right]);
      double sum=0.,pooling[W];
      for(int j=0;j<W;j++){
         V a=normal[i][j]=b*ca[j]+e*sa[j];
         double pool=1.-.31*a.z+.10*texture.grain[i]+texture.wobble[j]+.55*max(0.,dot(a,g));
         sum+=(pooling[j]=1.+(pool-1.)*seal);
      }
      if(bound)cap[i]=min(i?limit[i-1]:1.,i<L-1?limit[i]:1.)-.000002;
      for(int j=0;j<W;j++){
         double pool=pooling[j]*W/sum;
         sat_sum+=(sat[i][j]=1.-exp(-film*pool*3.3));
         double a=radius[i][j]=sqrt(area+excess*pool);
         if(bound){
            double y=min(a,max(cap[i],0.)),weight=(i==0||i==L-1)?.5:1.;
            lost+=weight*(a*a-max(area,y*y));
            if(cap[i]>a+.0005)weights+=weight;
         }
      }
   }
   double restore=lost/max(1.,weights),peak[L]={},gap=1.,through=0;
   for(int i=0;i<L;i++){
      for(int j=0;j<W;j++){
         double a=radius[i][j];
         if(bound){
           double original=a,y=min(a,max(cap[i],0.));
           a=radius[i][j]=sqrt(max(area,y*y)+(cap[i]>a+.0005?restore:0.));
           compression=max(compression,original-a);
           peak[i]=max(peak[i],a);
         }
         q[i][j]=x[i]+normal[i][j]*a;
      }
      if(i&&bound){double lower=limit[i-1]-max(peak[i],peak[i-1]);gap=min(gap,lower);through+=lower<0.;}
   }
   for(int i=0;i<L;i++)for(int j=0;j<W;j++){
      int idx=(k*L+i)*W+j;
      double dr=(radius[min(L-1,i+1)][j]-radius[max(0,i-1)][j])*((i==0||i==L-1)?1.:.5);
      V along=t[i]+normal[i][j]*(dr/.00545);
      xyz[idx]=packed(q[i][j]);
      normals[idx]=packed(unit(cross(q[i][(j+1)%W]-q[i][(j+W-1)%W],along)));
      double z=.022*texture.grain[i]+texture.tint[j];
      colors[idx]=packed(core*((1.-sat[i][j])*jitter[k])+V{.97+z,.73+z,.315+z}*sat[i][j]);
   }
   double* dst=metrics+k*5;
   dst[0]=bound;dst[1]=gap;dst[2]=through;dst[3]=compression;dst[4]=sat_sum;
  }
 });
}
