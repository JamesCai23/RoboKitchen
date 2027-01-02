// Same Hermite sections, folded cut faces, veins and droplets as foliage.py.
// Each output array is contiguous in the order used by the mesh topology.
struct F3 {float x,y,z;};
V cross3(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V normal3(V v){return v*(1/max(1e-10,sqrt(v.l2())));}
double dot3(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
struct Out {
 F3 *pos,*col; double *temperature;
 void put(int i,V p,V c,double t){
  pos[i]={float(p.x-.589),float(p.y+.295),float(p.z+.937)};
  col[i]={float(c.x),float(c.y),float(c.z)};temperature[i]=t;
 }
};
struct Rib {double rib,ripple,crimp,angle,twist,width,thick,depth,ridge;};
extern "C" void laminate(int start,int end,int count,int n,int onion,V* nodes,double* weights,
 Rib* shape,int* ridgeId,int* layer,double* soft,double* wet,double* acid,double* temp,double* inner,
 F3* pos,F3* col,double* T,F3* bead,F3* beadColor,double* beadT){
 static constexpr double x[]={-1.,-.91,-.46,.02,.53,.94,1.,.93,.45,0.,-.54,-.94,-1.};
 static constexpr double y[]={0.,.80,1.,1.,1.,.74,0.,-.77,-1.,-1.,-1.,-.76,0.};
 Out out{pos,col,T},water{bead,beadColor,beadT};
 V pale{.694,.45,.567},ruby=onion?V{.226,.012,.051}:V{.126,.00165,.0195};
 for(int j=start;j<end;j++){
  V p[25],path[25],second[5],axis;
  double radii[25],tt[25];
  for(int i=0;i<n;i++){
   V v{};for(int b=0;b<K;b++)v=v+nodes[K*j+b]*weights[K*i+b];p[i]=v;
  }
  double raw=soft[j],w=wet[j],a=min(.999,raw*.61+acid[j]*.39);
  V fresh=onion?(layer[j]==5?V{.225,.019,.111}:V{.55,.277,.357}):V{.164,.005,.125};
  for(int i=0;i<n;i++){
   auto& m=shape[n*j+i];
   V g=(p[min(n-1,i+1)]-p[max(0,i-1)])*((i>0&&i+1<n)?.5:1.);
   V tangent=normal3(g);
   axis=normal3(i==0?cross3(tangent,{.16,.18,1}):axis-tangent*dot3(axis,tangent));
   double angle=m.angle+raw*m.twist;
   V side=axis*cos(angle)+normal3(cross3(axis,tangent))*sin(angle);
   V normal=normal3(cross3(g,side));
   double flatten=onion?1.:1.+.18*raw*w*(1.-.30*m.rib);
   double width=m.width*(1.-.055*raw)*flatten;
   double thick=m.thick*(1.-.16*raw)/flatten;
   double curl=(onion?.00037:.00056)*(.68+.56*raw)*m.ripple;
   V dye=fresh+(pale-fresh)*(m.rib*(onion?.185:.42));
   V pigment=ruby*m.depth+V{.038,.003,.008}*m.rib;
   tt[i]=temp[j]+(inner[j]-temp[j])*(.14+.078*m.ripple);
   for(int b=0;b<13;b++){
    static constexpr double edge[]={1.0,0.2430081755257577,8.737103395697179e-06,3.276800000000001e-26,7.313715188902867e-05,0.3952917987596815,1.0,0.3367008620516144,6.283298708943148e-06,0.0,9.680691876825781e-05,0.3952917987596815,1.0};
    double e=edge[b];
    V point=p[i]+normal*(thick*y[b]*.5+curl*x[b]*x[b])+side*(width*x[b]*.5);
    V colour=((dye*(1-.43*e)+pale*(.43*e))*(1-a)+pigment*(a*(1+.11*e)))*(1-.135*w);
    out.put((j*n+i)*13+b,point,colour,tt[i]);
    if(!i || i==n-1){
     int k=count*n*13+(j+(i?count:0))*26+b;
     out.put(k,point,colour*1.12,tt[i]);out.put(k+13,p[i],colour*1.12,tt[i]);
    }
   }
   if(ridgeId[j]>=0){
    path[i]=p[i]+normal*(thick*.51+curl*m.ridge*m.ridge)+side*(width*m.ridge*.5);
    if(i>=6 && i<=10)second[i-6]=path[i]+side*(.0013*(i-6)/4.);
    radii[i]=(.000164+.00025*m.rib)*(1-raw*.36);
   }
   if(bead && !(j%4) && i==(j*7+3)%(n-4)+2){
    V centre=p[i]+normal*(thick*.47);
    double r=(.00027+.00052*w)*(1+.21*m.ripple);
    for(int h=0;h<=3;h++)for(int l=0;l<=6;l++){
     double lat=M_PI*(h/3.-.5),az=M_PI*l/3.;
     V d{cos(lat)*cos(az),cos(lat)*sin(az),sin(lat)};
     water.put(j/4*28+h*7+l,centre+d*r,{.134,.002,.019},tt[i]);
    }
   }
  }
  if(ridgeId[j]<0)continue;
  V vein=pale*(1-a)+V{.168,.008,.032}*a;
  for(int branch=0;branch<2;branch++){
   V* curve=branch?second:path;
   int length=branch?5:n;
   int offset=count*(n+4)*13+5*(ridgeId[j]*length+(branch?ridgeId[count]*n:0));
   for(int i=0;i<length;i++){
    V forward=normal3(curve[min(length-1,i+1)]-curve[max(0,i-1)]);
    V u=normal3(cross3(forward,{.16,.18,1})),v=normal3(cross3(u,forward));
    int item=branch?i+6:i;
    double r=radii[item]*(branch?.6:1.);
    V dirs[]={u,v,u*(-1),v*(-1),u};
    for(int b=0;b<5;b++)out.put(offset+i*5+b,curve[i]+dirs[b]*r,vein,tt[item]);
   }
  }
 }
}

extern "C" void camera_project(int n,F3* v,double* temp,double* view,double fx,double fy,double* output){
 for(int i=0;i<n;i++){
  auto p=v[i];auto a=[&](int col){return p.x*view[col]+p.y*view[col+4]+p.z*view[col+8]+view[col+12];};
  double z=-a(2),d=max(.001,z);
  output[4*i]=576+a(0)*fx/d;output[4*i+1]=324-a(1)*fy/d;output[4*i+2]=z;output[4*i+3]=temp[i];
 }
}
extern "C" void extrema(int n,F3* p,F3* box){
 F3 low=p[0],high=low;
 for(int i=1;i<n;i++){
  low.x=min(low.x,p[i].x);low.y=min(low.y,p[i].y);low.z=min(low.z,p[i].z);
  high.x=max(high.x,p[i].x);high.y=max(high.y,p[i].y);high.z=max(high.z,p[i].z);
 }
 box[0]=low;box[1]=high;
}
extern "C" void maxima(int n,V* p,int* loc,int count,double* x,double* y,double radius,double* heights){
 // Exact radius lookup. Hash collisions only add distance checks.
 constexpr int B=64;
 int head[B*B];fill_n(head,B*B,-1);
 static thread_local vector<int> next;next.resize(n);
 auto bin=[&](int a,int b){return (a&(B-1))*B+(b&(B-1));};
 auto cell=[&](double x){return int(floor(x/radius));};
 for(int i=0;i<n;++i)if(loc[i]==4){
  auto& first=head[bin(cell(p[i].x),cell(p[i].y))];
  next[i]=first;first=i;
 }
 for(int j=0;j<count;j++){
  double z=.006;int a=cell(x[j]),b=cell(y[j]);
  for(int u=a-1;u<=a+1;++u)for(int v=b-1;v<=b+1;++v)
   for(int i=head[bin(u,v)];i>=0;i=next[i]){
    if(p[i].z<=z)continue;
    double dx=p[i].x-x[j],dy=p[i].y-y[j];
    if(dx*dx+dy*dy<radius*radius)z=p[i].z;
   }
  heights[j]=z;
 }
}

// A packed grain cloud uses the same varied 5 by 9 surface as Mesh.balls.
// Fill the final float buffers directly, with the same world origin as laminate.
extern "C" void cloud(int count,V* centre,V* tone,V* unit,double* gain,V* radius,
                      F3* pos,F3* col,double* temperature,double T) {
 Out out{pos,col,temperature};
 for(int j=0;j<count;++j)for(int i=0;i<45;++i){
  V d=unit[i];
  out.put(j*45+i,centre[j]+V{d.x*radius->x,d.y*radius->y,d.z*radius->z},tone[j]*gain[i],T);
 }
}
