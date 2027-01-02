// Vertical columns of compliant food, connected by bending-limited ribbons.
// Horizontal contact spans are discs swept along each material centreline.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
constexpr int K=13;
struct Node {double x,y,z,v,base,load,below;};
struct Body {
 double x,y,a,vx,vy,w,m,r,h,span,rank,kind,scale,flex;
 double tx,ty,ta,tz,grip,fx,fy,fz,work,impulse,slide,gap;
 Node b[K];
};
struct Cell { double x,y,z,r; int i,next; };
constexpr int H=131071;
static int bucket[H],tick[H],epoch;
static int key(int x,int y){return (unsigned(x)*73856093u ^ unsigned(y)*19349663u)%H;}
double cap(double x,double a){return clamp(x,-a,a);}
extern "C" void advance(int n, Body* p, int* ids, int count, double* vessels, int nv, double dt, int steps, double* fork) {
 vector<Cell> cells(n*K);
 double largest=0;
 for(int k=0;k<count;k++){auto& o=p[ids[k]];largest=max(largest,o.r*o.scale);}
 vector<int> onfork(n);
 vector<double> borne(n);
 for(int t=0;t<steps;t++){
  int nc=0; epoch++;
  double vz=0,cx=0,cy=0,cz=0,extension=0,vx=0,vy=0;
  if(fork){
   auto lerp=[&](int i,int j){return fork[i]+(fork[j]-fork[i])*(t+1)/steps;};
   auto path=[&](int k,int l){
     double u=double(l)/steps;
     return fork[k]+(fork[k+3]-fork[k])*u*u*(3-2*u)
       +steps*dt*u*(1-u)*((1-u)*fork[13+k]-u*fork[15+k]);
   };
   auto height=[&](int l){
     double u=double(l)/steps;
     return fork[2]+(fork[5]-fork[2])*u*u*(3-2*u)
       +steps*dt*u*(1-u)*((1-u)*fork[17]-u*fork[18]);
   };
   cx=path(0,t+1);cy=path(1,t+1);cz=height(t+1);extension=lerp(6,7);
   vz=(cz-height(t))/dt;
   fill(borne.begin(),borne.end(),0.);
   vx=(cx-path(0,t))/dt;vy=(cy-path(1,t))/dt;
  }
  for(int id=0;id<count;id++){
   int i=ids[id]; Body &o=p[i]; double M=o.m*.001, r=o.r*o.scale;
   double ax=0,ay=0,alpha=0;
   bool coupled=false;
   if(fork)for(Node &b:o.b){
    int u=int(b.below);
    if(b.z-o.h-b.base<.00005 && (u==-100 || (u>=0 && onfork[u])))coupled=true;
   }
   onfork[i]=coupled;
   if(coupled){
    // No spring or positional target for cargo. Bounded static traction
    // follows tine velocity only through compressive support paths.
    ax=(vx-o.vx)/dt;
    ay=(vy-o.vy)/dt;
    double q=min(1.,6.2/(hypot(ax,ay)+1e-12));ax*=q;ay*=q;
    alpha=-26.*o.w;
   } else if(o.grip>0){
    ax=(o.tx-o.x)*1400-69*o.vx; ay=(o.ty-o.y)*1400-69*o.vy;
    double q=min(1.,29./(hypot(ax,ay)+1e-12)); ax*=q;ay*=q;
    alpha=cap((o.ta-o.a)*880-55*o.w,110.);
   }
   else { double f=min(1./dt,4.8/(hypot(o.vx,o.vy)+1e-9));ax=-o.vx*f;ay=-o.vy*f;alpha=-o.w*26.; }
   o.vx+=ax*dt;o.vy+=ay*dt;o.w+=alpha*dt;
   o.x+=o.vx*dt;o.y+=o.vy*dt;o.a+=o.w*dt;
   o.fx=M*ax;o.fy=M*ay;o.fz=0;
   o.work+=dt*M*(ax*o.vx+ay*o.vy+alpha*o.w*o.span*o.span/3);
   double cs=cos(o.a)*o.scale,sn=sin(o.a)*o.scale,hh=o.h,xx[K],yy[K],lo[K],prior[K],v[K];
   for(int j=0;j<K;j++){
    Node &b=o.b[j]; prior[j]=b.z;
    double x=xx[j]=o.x+b.x*cs-b.y*sn, y=yy[j]=o.y+b.x*sn+b.y*cs;
    b.load=0;
    // Coincident stations of the same ring sample a single support
    // query. No cells of this body enter the grid until all K queries
    // finish. Prior height is part of the tine/overhead test. Keep each
    // station's independent velocity, spring, flexion and load solve.
    if(j && x==xx[j-1] && y==yy[j-1] && prior[j]==prior[j-1]){
     b.base=o.b[j-1].base;
     b.below=o.b[j-1].below;
    } else {
    b.base=-1;b.below=-1;
    for(int k=0;k<nv;k++){
     if(k>=10 && o.kind==7)continue;auto a=vessels+6*k;
     if(a[5]==-101){
        if(o.kind==0 && abs(x-a[0])<=a[3] && abs(y-a[1])<=a[4] && a[2]>b.base){
          b.base=a[2];b.below=-101;
        }
        continue;
     }
     // Every support below uses a radial test no wider than R + 2 mm.
     if(abs(x-a[0])>a[3]+.002 || abs(y-a[1])>a[3]+.002)continue;
     double d=hypot(x-a[0],y-a[1]);
     if(a[5]==-102){
        // Compliant noodle bundle with a low rolled edge, radial crown
        // shared with the wound strand mesh.
        if(d<a[3]){
         const double z=a[2]-.016*pow(d/a[3],3);
         if(z>b.base){b.base=z;b.below=-k-2;}
        }
        continue;
     }
     if(d<a[3]+.002){
      double s=max(0.,(d+r*.63-a[4])/(a[3]-a[4]));
      double bottom=a[2]+a[5]*min(1.,s*s);
      if(k==3 && abs(x-a[0])<=.103 && abs(y-a[1])<=.099)
        bottom+=.00125+.00025*sin((x-a[0])*300)*cos((y-a[1])*615);
      if(bottom>b.base){b.base=bottom;b.below=-k-2;}
     }
    }
    // Extend the tapered nose at the substrate. In transit a tool passing
    // overhead can never collect food underneath it.
    double rise=max(0.,vz*dt);
    if(fork && extension>0 && cz>b.base && prior[j]-hh>=cz-rise-.0019){
     double dx=x-cx, back=(y-cy)*fork[8], w=fork[9], h=fork[10];
     double tine=clamp(round(dx/fork[11])*fork[11],-w,w);
     if(back<=h && back>=h*(1-2*extension) && abs(dx-tine)<r+fork[12]){
      b.base=cz;b.below=-100;
     }
    }
    int ix=floor(x/.024),iy=floor(y/.024);
    // Keep the ordering of candidate contacts, including ties. Reject
    // only cells further than the sum of radii in at least one axis.
    double pad=r+largest+1e-12;
    int x0=max(ix-1,int(floor((x-pad)/.024))),x1=min(ix+1,int(floor((x+pad)/.024)));
    int y0=max(iy-1,int(floor((y-pad)/.024))),y1=min(iy+1,int(floor((y+pad)/.024)));
    for(int u=x0;u<=x1;u++)for(int l=y0;l<=y1;l++){
     int k=key(u,l); if(tick[k]!=epoch)continue;
     for(int f=bucket[k];f>=0;f=cells[f].next){
      auto &c=cells[f];if(c.z<=b.base)continue;
      if(onfork[c.i] && !coupled && c.z-2*p[c.i].h>prior[j]+hh+.001)continue;
      double d=(x-c.x)*(x-c.x)+(y-c.y)*(y-c.y),rr=c.r+r;
      if(d<rr*rr){
       double z=c.z-min(hh*.32,.001)*max(0.,(d/(rr*rr)-.7)/.3);
       if(z>b.base){b.base=z;b.below=c.i;}
      }
     }
    }
    }
    double f=o.grip>0?cap((o.tz-b.z)*1300-69*b.v+9.81,36.):0.;
    double force=M*f/K; o.fz+=force;
    b.v+=(f-9.81)*dt;
    v[j]=b.v; b.z+=b.v*dt;
    o.work+=force*b.v*dt;
    lo[j]=b.base+hh;
    b.z=max(b.z,lo[j]);
   }
   // Unilateral flexion limit, with contact on the neighbouring segment.
   for(int j=1;j<K;j++)o.b[j].z=max(o.b[j].z,o.b[j-1].z-o.flex);
   for(int j=K-2;j>=0;j--)o.b[j].z=max(o.b[j].z,o.b[j+1].z-o.flex);
   double gap=100.;
   for(int j=0;j<K;j++){
    Node &b=o.b[j];
    double correction=b.z-prior[j]-v[j]*dt;
    double reaction=M*max(0.,correction)/(K*dt);
    b.load=reaction/dt;
    if(reaction>1e-12){
     o.impulse+=max(0.,-v[j]-9.82*dt)*M/K;
     o.slide+=reaction*hypot(o.vx,o.vy);
    }
    // A contacted node leaves a moving constraint with its normal speed.
    // Count the momentum change once, including the flex-limited stations.
    bool held=coupled || b.below==-100 || (b.below>=0 && onfork[int(b.below)]);
    b.v=correction>1e-12?(held ? max(v[j],vz) : 0.):v[j];
    if(fork)b.load=M*max(0.,b.v-v[j])/(K*dt);
    gap=min(gap,b.z-lo[j]);
    // Adjacent identical entries have identical support owner and
    // radius. Store one, preserving all nonidentical candidates in order.
    if(j && xx[j]==xx[j-1] && yy[j]==yy[j-1] && b.z==o.b[j-1].z)continue;
    int k=key(floor(xx[j]/.024),floor(yy[j]/.024));
    cells[nc]={xx[j],yy[j],b.z+hh,r,i,tick[k]==epoch?bucket[k]:-1};
    tick[k]=epoch;bucket[k]=nc++;
   }
   if(fork && !coupled && o.y<-1 && o.kind<7 && fork[7]<fork[6]){
    // Impact on the domed noodles and slope of the piled topping.
    // Tangential rebound is capped at 35% of incident speed.
    double impulse=0;
    for(int j=0;j<K;j++)if(o.b[j].load>0)impulse+=max(0.,-v[j]-.09)/K;
    double dx=o.x-cx,dy=o.y-cy,D=hypot(dx,dy);
    double u=min(.175,.35*impulse);
    if(D>.001 && D<.078){
     o.vx+=u*dx/D;
     o.vy+=u*dy/D;
    }
   }
   o.gap=gap;
  }
  if(fork){
   // Back-substitute the constraints of this substep. Internal bending
   // transfers reactions at cantilevered stations to the loaded contacts.
   // Each lower body receives only the part actually resting on it.
   double reaction=0;
   for(int id=count-1;id>=0;--id){
    const int i=ids[id]; Body& o=p[i]; double total=borne[i],patch=0;
    for(Node& b:o.b){
     total+=b.load;
     if(abs(b.z-o.h-b.base)<1.e-6)patch+=b.load;
    }
    if(patch<=0)continue;
    for(Node& b:o.b){
     b.load=abs(b.z-o.h-b.base)<1.e-6 ? total*(b.load/patch) : 0.;
     if(b.below>=0)borne[int(b.below)]+=b.load;
     if(b.below==-100)reaction+=b.load;
    }
   }
   fork[19+t]=reaction;
   fork[19+steps+t]=reaction*vz*dt;
  }
 }
}
// Perspective-correct visible-surface registration at pixel (4u+2,4v+2).
extern "C" void thermal(int n,float* xyzt,int* tri,int* ids,float* map) {
 for(int i=0;i<n;i++){
    float *a=xyzt+4*tri[i*3],*b=xyzt+4*tri[i*3+1],*c=xyzt+4*tri[i*3+2];
    if(min({a[2],b[2],c[2]})<.008)continue;
    float ax=a[0],ay=a[1],bx=b[0],by=b[1],cx=c[0],cy=c[1];
    int x0=max(0,int(ceil(min({ax,bx,cx})))),x1=min(287,int(floor(max({ax,bx,cx}))));
    int y0=max(0,int(ceil(min({ay,by,cy})))),y1=min(161,int(floor(max({ay,by,cy}))));
    if(x0>x1||y0>y1)continue;
    float det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
    if(abs(det)<1e-9)continue;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
       float u=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det;
       float v=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det,w=1-u-v;
       if(min({u,v,w})<0)continue;
       u/=a[2];v/=b[2];w/=c[2];
       float z=1/(u+v+w);
       float* q=map+4*(288*y+x);
       if(q[0]>0&&q[0]<z)continue;
       q[0]=z;q[1]=z*(u*a[3]+v*b[3]+w*c[3]);q[2]=ids[i];q[3]=i;
    }
 }
}


// Area-weighted normals, in original vertex order. Keep the input float
// cross product and three double accumulators as in numpy.bincount.
extern "C" void unit_normal(int n,int nt,float* p,int* tris,float* out,float* bounds){
  vector<double> accum(3*n,0.);
  for(int c=0;c<3;c++)bounds[c]=bounds[c+3]=p[c];
  for(int i=0;i<n;i++)for(int k=0;k<3;k++){
    float x=p[3*i+k];
    bounds[k]=min(bounds[k],x);
    bounds[k+3]=max(bounds[k+3],x);
  }
  for(int i=0;i<nt;i++){
    int* t=tris+3*i;
    const float *a=p+3*t[0],*b=p+3*t[1],*c=p+3*t[2];
    float u[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]};
    float v[3]={c[0]-a[0],c[1]-a[1],c[2]-a[2]};
    for(int k=0;k<3;k++){
      int y=(k+1)%3,z=(k+2)%3;
      double f=u[y]*v[z]-u[z]*v[y];
      for(int j=0;j<3;j++)accum[3*t[j]+k]+=f;
    }
  }
  for(int i=0;i<n;i++){
    double* a=&accum[3*i]; float* q=out+3*i;
    for(int k=0;k<3;k++)q[k]=float(a[k]);
    float norm=max(1e-13f,sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]));
    for(int k=0;k<3;k++)q[k]/=norm;
  }
}
extern "C" void project_to_sensor(int n,int nt,float* p,int* tris,float* temp,int* ids,double* cal,float* map){
  vector<float> grid(4*n);
  int reject=31;
  for(int i=0;i<n;i++){
    float* v=p+3*i;
    double d[3]={v[0]-cal[0],v[1]-cal[1],v[2]-cal[2]};
    auto dot=[&](int k){return d[0]*cal[k]+d[1]*cal[k+1]+d[2]*cal[k+2];};
    double z=-dot(9),inv=cal[12]*32./max(.0001,z);
    float* q=grid.data()+4*i;
    q[0]=float((dot(3)*inv+573.5)*.25);
    q[1]=float((-dot(6)*inv+321.5)*.25);
    q[2]=z;q[3]=temp[i];
    reject &= int(q[0]<0)+2*int(q[1]<0)+4*int(q[0]>287)+8*int(q[1]>161)+16*int(q[2]<.008);
  }
  if(!reject)thermal(nt,grid.data(),tris,ids,map);
}

// Same 73 x 24 chart per strip, plus 58 seven-sided coating grains.
// The immutable chart comes from the recipe's seeded NumPy fields.
extern "C" void ribbon(int count,Body* bodies,double* shape,double* contour,int* grain,
    double* sphere,double* material,double* pos,double* rgb,double* degrees,int* groups){
 constexpr int rows=73, around=24, n=rows*around, per=n+58*28;
 const double flesh[]={.32,.021,.026},marble[]={.87,.49,.34},done[]={.39,.166,.088},
   powder[]={.88,.79,.665},toasted[]={.072,.015,.003},dark[]={.121,.017,.003},
   red[]={.366,.061,.008},salt[]={.65,.272,.056};
 for(int i=0;i<count;i++){
  Body& a=bodies[i];
  double *m=material+22*i;
  const double scale=a.scale,h=a.h,sc=cos(a.a),ss=sin(a.a);
  const double coat=m[18],hd=m[19],spin=m[20];
  double xx[rows],yy[rows],zz[rows],fields[rows][6];
  double gelavg=0,glazeavg=0;
  for(int j=0;j<rows;j++){
    auto& field=fields[j];
    int k=min(1,j/36); double t=(j-36*k)/36.;
    for(int r=0;r<6;r++){
      double* v=m+3*r+k;
      field[r]=v[0]+(v[1]-v[0])*t;
    }
    gelavg+=field[2];glazeavg+=field[4];
    int l=min(11,j/6);double f=(j-6*l)/6.;
    auto& u=a.b[l];auto& v=a.b[l+1];
    double* c=contour+4*(rows*i+j);
    xx[j]=(u.x+(v.x-u.x)*f+c[0]+c[1])*scale;
    yy[j]=(u.y+(v.y-u.y)*f+.0028*field[0]*c[2])*scale;
    zz[j]=u.z+(v.z-u.z)*f;
  }
  groups[59*i]=glazeavg/rows>.18?0:gelavg/rows>.23?1:coat>.28?2:3;
  for(int j=0;j<rows;j++){
    double crisp=fields[j][0],brown=fields[j][1],gel=fields[j][2],
           cook=clamp((fields[j][3]-36.)/41.,0.,1.),glaze=fields[j][4];
    int j1=min(j+1,rows-1),j0=max(0,j-1);
    double dx=xx[j1]-xx[j0],dy=yy[j1]-yy[j0];
    double norm=max(sqrt(dx*dx+dy*dy),1e-10);
    double ct=cos(contour[4*(i*rows+j)+3]+spin),st=sin(contour[4*(i*rows+j)+3]+spin);
    double lo=.3*h,hi=.3*h,Y[around],H[around];
    for(int k=0;k<around;k++){
      double* d=shape+12*(n*i+j*around+k);
      double lobes=d[0]*(1+d[1]*(.048+.125*crisp)+d[2]);
      double y=d[3]*a.r*scale*lobes,z=d[4]*hd*lobes;
      Y[k]=y*ct-z*st;H[k]=z*ct+y*st;
      H[k]+=h*crisp*(.28*d[7]-.057)*((H[k]>0)-(H[k]<0));
      lo=max(lo,-H[k]);hi=max(hi,H[k]);
    }
    for(int k=0;k<around;k++){
      int v=i*per+j*around+k;
      double* d=shape+12*(n*i+j*around+k);
      double grit=d[1],fleck=d[5],blister=d[6],flake=d[7],strand=d[8],fat=d[9],amber=d[10];
      double u=Y[k]*(1+crisp*(.22*flake+.049*blister));
      double x=xx[j]-dy/norm*u,y=yy[j]+dx/norm*u;
      double z=H[k]*(h/(H[k]<0?lo:hi))*(1-crisp*.16*max(0.,-grit-.06));
      pos[3*v]=x*sc-y*ss+a.x;pos[3*v+1]=x*ss+y*sc+a.y;pos[3*v+2]=zz[j]+z;
      degrees[v]=fields[j][5];
      double flour=coat*(.71+.23*grit+.08*strand)*(1-.87*gel);
      double toast=clamp(1.07*brown+.20*fleck*crisp-.36*flake,0.,1.);
      double sauce=glaze*(.36+.29*grit),dust=min(.64,.61*crisp*flake);
      for(int r=0;r<3;r++){
        double c=flesh[r]+(marble[r]-flesh[r])*fat;
        c+=(done[r]-c)*cook;c+=(powder[r]-c)*flour;c+=(toasted[r]-c)*toast;
        c+=(dark[r]+(red[r]-dark[r])*amber-c)*sauce;
        c+=(salt[r]-c)*dust;c*=1+.56*(flake*crisp);
        rgb[3*v+r]=c*d[11];
      }
    }
  }
  if(coat>.12)for(int j=0;j<58;j++){
    int e=grain[58*i+j],v=per*i+e;
    double grit=shape[12*(n*i+e)+1],crisp=fields[e/around][0];
    groups[59*i+j+1]=crisp>.5?1:groups[59*i];
    double r=(.00024+.00083*abs(grit))*coat*(.63+.52*crisp);
    double scale[3]={r*1.4,r,r*.81};
    for(int k=0;k<28;k++){
      int p=per*i+n+28*j+k;
      degrees[p]=degrees[v];
      for(int l=0;l<3;l++){
        pos[p*3+l]=pos[3*v+l]+sphere[3*k+l]*scale[l];
        rgb[p*3+l]=rgb[3*v+l]*(1.19+.7*grit);
      }
    }
  }
 }
}

// Complete noodle tubes retain their seeded material coordinates.
extern "C" void nest_pose(int n,const double* x,const double* mat,float* v){
 for(int i=0;i<n;++i,x+=3,v+=3){
   v[0]=x[0]*mat[0]-x[1]*mat[1]+mat[2];
   v[1]=x[1]*mat[0]+x[0]*mat[1]+mat[3];
   v[2]=x[2]+mat[4];
 }
}
