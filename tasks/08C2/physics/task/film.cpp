// Same 3x contact lattice and conservative transfer as ribbon.py.
// Two worklists alternate; receivers join NEXT pass only.
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
using namespace std;
constexpr int N=192,W=N*4+1,H=N*3+1,L=N+1,S=L*L;
constexpr double rho=1.26e6;
extern "C" int deposit(int count,const double *data,double shrink,double *m,double *e,double *portions){
 // A fixed contact patch has a linear map from liquid packet temperatures
 // to heat at each receiver. Re-evaluate it on every thermal observation.
 struct Entry {int k,parcel;double g;};
 struct Edge {int k;double fraction;};
 static vector<Entry> weights;
 static vector<Edge> flows;
 static vector<int> ends;
 static vector<double> prior,depth,cellmass;
 static array<double,12> amounts;
 static double lastscale=0;
 bool same=prior.size()==size_t(6*count) && shrink==lastscale;
 for(int k=0;same&&k<6*count;k++)if(k%6!=3 && prior[k]!=data[k])same=false;
 if(same){
  copy(depth.begin(),depth.end(),m);
  copy(amounts.begin(),amounts.end(),portions);
  for(auto a:weights)e[a.k]+=a.g*data[6*a.parcel+3];
  size_t start=0;
  vector<double> heat;
  for(size_t end:ends){
   heat.clear();
   for(size_t i=start;i<end;i++){
    auto q=flows[i];double h=e[q.k]*q.fraction;
    heat.push_back(h);e[q.k]-=4*h;
   }
   for(size_t i=start;i<end;i++){
    int k=flows[i].k;
    for(int to:{k<W*(H-1)?k+W:k,k>=W?k-W:k,k%W<W-1?k+1:k,k%W?k-1:k})e[to]+=heat[i-start];
   }
   start=end;
  }
  double target=0,total=0;
  for(int i=0;i<count;i++)target+=data[i*6+2]*data[i*6+3];
  for(int k=0;k<H*W;k++)if(cellmass[k]){
   total+=e[k];e[k]/=cellmass[k];
  }
  return abs(target-total)<1e-6?0:-4;
 }
 // During drizzle each new packet can change the previous packet's end
 // tangent. Keep only kernels whose packet and both neighbours still
 // match in material coordinates. Heat and flux are never carried over.
 int prefix=0;
 if(shrink==lastscale){
  for(;prefix<count && 6*(prefix+1)<=int(prior.size());prefix++){
   const double *a=data+6*prefix,*b=prior.data()+6*prefix;
   if(a[0]!=b[0]||a[1]!=b[1]||a[2]!=b[2]||a[4]!=b[4]||a[5]!=b[5])break;
  }
 }
 int keep=max(0,prefix-1);
 while(!weights.empty() && weights.back().parcel>=keep)weights.pop_back();
 flows.clear();ends.clear();
 const double dx=.296*shrink/(W-1),dy=.196*shrink/(H-1),pin=.0041*rho*dx*dy;
 double total=0;
 vector<int> active,next;
 vector<char> marked(W*H);
 auto offer=[&](int i){if(!marked[i] && m[i]>1.001*pin){next.push_back(i);marked[i]=1;}};
 for(int n=0;n<keep;n++)total+=data[6*n+2];
 for(auto a:weights){
  m[a.k]+=a.g;e[a.k]+=a.g*data[6*a.parcel+3];offer(a.k);
 }
 for(int n=keep;n<count;n++){
  auto q=data+6*n;
  double x[2]{},y[2]{};
  for(int h=0;h<2;h++){
   int j=n+(h?1:-1);
   if(j<0 || j>=count)continue;
   auto p=data+6*j;
   if(p[5]==q[5] && abs(q[4]-p[4])==1){x[h]=.5*(p[0]-q[0]);y[h]=.5*(p[1]-q[1]);}
  }
  double ds=sqrt(x[0]*x[0]+y[0]*y[0])+sqrt(x[1]*x[1]+y[1]*y[1]);
  double r=clamp(.461*sqrt(q[2]/(rho*max(.00036,ds))),.00044,.00285);
  total+=q[2];
  for(int h=0;h<2;h++)for(double a:{.25,.75}){
   double u=(q[0]+a*x[h])/dx+2*N,v=(q[1]+a*y[h])/dy+1.5*N;
   if(u<0 || u>=W-1 || v<0 || v>=H-1)return -1;
   int indices[400],len=0;double w[400],sum=0;
   for(int j=max(0,int(ceil(v-r/dy)));j<=min(H-1,int(v+r/dy));j++){
    double Y=(v-j)*dy;
    for(int i=max(0,int(ceil(u-r/dx)));i<=min(W-1,int(u+r/dx));i++){
     double X=(u-i)*dx,z=1-(X*X+Y*Y)/(r*r);
     if(z>0){indices[len]=j*W+i;w[len]=pow(z,.48);sum+=w[len++];}
    }
   }
   if(!len)return -2;
   double mult=.25*q[2]/sum;
   for(int l=0;l<len;l++){
    int k=indices[l];double g=mult*w[l];m[k]+=g;e[k]+=g*q[3];offer(k);weights.push_back({k,n,g});
   }
  }
 }
 vector<double> fm,fe;
 for(int it=0;it<92 && !next.empty();it++){
  swap(active,next);next.clear();
  fm.resize(active.size());fe.resize(active.size());
  for(size_t i=0;i<active.size();i++){
   int k=active[i];marked[k]=0;
   fm[i]=(m[k]-pin)*.23;fe[i]=fm[i]*e[k]/m[k];
   flows.push_back({k,fm[i]/m[k]});
   m[k]-=4*fm[i];e[k]-=4*fe[i];
  }
  ends.push_back(flows.size());
  for(size_t i=0;i<active.size();i++){
   int k=active[i];
   offer(k);
   for(int to:{k<W*(H-1)?k+W:k,k>=W?k-W:k,k%W<W-1?k+1:k,k%W?k-1:k}){
    m[to]+=fm[i];e[to]+=fe[i];offer(to);
   }
  }
 }
 cellmass.assign(m,m+W*H);
 double mass=0,heat=0;
 for(int k=0;k<W*H;k++)if(m[k]){
  mass+=m[k];heat+=e[k];e[k]/=m[k];
  m[k]/=dx*dy*rho;if(k%W==0||k%W==W-1)m[k]*=2;if(k<W||k>=(H-1)*W)m[k]*=2;
 }
 double target=0;
 for(int i=0;i<count;i++)target+=data[6*i+2]*data[6*i+3];
 if(abs(mass-total)>1e-7||abs(heat-target)>1e-6)return -3;
 double sum=0;
 for(int k=0;k<12;k++){
  double integral=0;
  for(int y=0;y<N;y++){
   auto row=m+(k/4*N+y)*W+k%4*N;
   for(int x=0;x<N;x++)integral+=row[x]+row[x+W+1]+2*(row[x+1]+row[x+W]);
  }
  sum+=portions[k]=integral*dx*dy*rho/6;
 }
 double scale=total/sum;
 for(int i=0;i<12;i++)portions[i]*=scale;
 for(int k=0;k<W*H;k++)m[k]*=scale;
 prior.assign(data,data+6*count);lastscale=shrink;
 depth.assign(m,m+W*H);copy(portions,portions+12,amounts.begin());
 return 0;
}
// Exact triangle interpolation and consistent lumped area in the compressed kerf.
using D3=array<double,3>;
extern "C" void contact(const D3 *p,const double *syrup,D3 *surface,double *wet,double *area){
 for(int y=0;y<L;y++)for(int x=0;x<L;x++){
  int i=min(x/3,63),j=min(y/3,63),a=j*65+i,b=a+1,c=a+65,l=y*L+x;
  double u=x/3.-i,v=y/3.-j;
  if(u+v>1){a+=66;swap(u,v);u=1-u;v=1-v;}
  double w=1-u-v;
  for(int d=0;d<3;d++)surface[l][d]=p[a][d]*w+p[b][d]*u+p[c][d]*v;
  wet[l]=w*syrup[a]+u*syrup[b]+v*syrup[c];
 }
 auto add=[&](int i,int j,int k){
  auto &a=surface[i],&b=surface[j],&c=surface[k];
  double da=abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))*(rho/6);
  area[i]+=da;area[j]+=da;area[k]+=da;
 };
 for(int y=0;y<N;y++)for(int x=0;x<N;x++){
  int k=y*L+x;add(k,k+1,k+L);add(k+1,k+L+1,k+L);
 }
}
extern "C" int compress(const double *h,const double *T,const D3 *p,const double *off,
                        int *faces,float *points,float *temp,float *tone,int *n){
 int nf=0,nv=0;
 vector<int> idx(S,-1);
 auto add=[&](int k){
  if(idx[k]<0){
   int y=k/L,x=k%L;
   int j=idx[k]=nv++;
   double ct=T[k];
   if(h[k]<=1e-9){
    double heat=0;int count=0;
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)if(a||b){
     double v=T[(y+a+L)%L*L+(x+b+L)%L];
     if(v>0){heat+=v;count++;}
    }
    ct=heat/max(1,count);
   }
   temp[j]=ct;double val=.98+.02*tanh(h[k]/.001);
   for(int d=0;d<3;d++){
    points[3*j+d]=p[k][d]+off[d]+(d==2?h[k]:0.);
    tone[3*j+d]=val*(d==0?1.:d==1?.935:.79);
   }
  }
  faces[nf++]=idx[k];
 };
 for(int s=0;s<2;s++)for(int y=0;y<N;y++)for(int x=0;x<N;x++){
  int k=y*L+x,a=k+s,b=s?k+1+L:k+1,c=k+L;
  if(h[a]>1e-9||h[b]>1e-9||h[c]>1e-9){add(a);add(b);add(c);}
 }
 *n=nv;return nf/3;
}
// The two passes include the same zero extension as uniform_filter(..., mode='constant').
static void box(const double *in,double *out,int r, double *tmp){
 double scale=1./(2*r+1);
 double sum[L]{};
 for(int i=0;i<r*L;i++)sum[i%L]+=in[i];
 for(int y=0;y<L;y++){
  for(int i=0;i<L;i++){
   int k=y*L+i;
   if(y+r<L)sum[i]+=in[k+r*L];
   if(y>r)sum[i]-=in[k-(r+1)*L];
   tmp[k]=sum[i]*scale;
  }
  double horiz=0;
  auto row=tmp+y*L;
  for(int i=0;i<r;i++)horiz+=row[i];
  for(int i=0;i<L;i++){
   if(i+r<L)horiz+=row[i+r];
   if(i>r)horiz-=row[i-r-1];
   out[y*L+i]=horiz*scale;
  }
 }
}
static int refl(int a){return a<0?-a-1:a>=L?2*L-1-a:a;}
static void capacities(const D3 *p,const double *w,double *limit,double *smooth){
 double kernel[17],sum=0;
 for(int d=-8;d<=8;d++)sum+=kernel[d+8]=exp(-d*d/8.);
 for(auto &k:kernel)k/=sum;
 for(int y=0;y<L;y++)for(int x=0;x<L;x++){
  double v=0;
  for(int d=-8;d<=8;d++)v+=kernel[d+8]*p[refl(y+d)*L+x][2];
  smooth[y*L+x]=v;
 }
 for(int y=0;y<L;y++)for(int x=0;x<L;x++){
  double v=0;
  for(int d=-8;d<=8;d++)v+=kernel[d+8]*smooth[y*L+refl(x+d)];
  int i=y*L+x;
  limit[i]=w[i]*(.00383-clamp(p[i][2]-v,-.00029,.00029));
 }
}
static void relax(double *h,double *T,const double *limit,const double *w,const double *wet,double *work){
 double *tmp=work,*room=tmp+S,*mass=room+S,*heat=mass+S,
        *source=heat+S,*avg=source+S,*ask=avg+S,*give=ask+S;
 for(int i=0;i<S;i++){
  heat[i]=(mass[i]=w[i]*h[i])*T[i];
 }
 for(int r:{3,5,8,12,18,26,36,48,60,72}){
  double high=0;
  for(int k=0;k<S;k++)high=max(high,mass[k]-limit[k]);
  if(high<1e-12)break;
  fill(room,room+S,0.);
  for(int k=0;k<S;k++)if(mass[k]>.16*limit[k]){
   int x=k%L;
   for(int o=max(0,k/L-1);o<=min(N,k/L+1);o++)
    for(int j=max(0,x-1);j<=min(N,x+1);j++)room[o*L+j]=1.;
  }
  for(int k=0;k<S;k++)room[k]*=max(0.,limit[k]-mass[k])*(mass[k]>.03*limit[k]?1.:.54*(1.-.96*wet[k]));
  box(room,avg,r,tmp);
  for(int k=0;k<S;k++)source[k]=avg[k]>1e-15?max(0.,mass[k]-limit[k])/avg[k]:0;
  box(source,ask,r,tmp);
  for(int k=0;k<S;k++){ask[k]=max(0.,ask[k]);room[k]/=max(1.,ask[k]);}
  box(room,avg,r,tmp);
  for(int k=0;k<S;k++){give[k]=source[k]*max(0.,avg[k]);source[k]*=T[k];}
  box(source,avg,r,tmp);
  for(int k=0;k<S;k++){
   mass[k]+=room[k]*ask[k]-give[k];
   heat[k]+=room[k]*max(0.,avg[k])-give[k]*T[k];
   T[k]=mass[k]>1.e-13?heat[k]/mass[k]:0.;
  }
 }
 for(int k=0;k<S;k++)h[k]=w[k]>1.e-14?mass[k]/w[k]:0.;
}
extern "C" int coats(const D3 *tops,const double *wetness,const double *film,const double *temperature,
        const double *g,const double *origin,int *faces,float *points,float *temp,float *tone,
        int *sizes,double *depth,double *tempgrid,D3 *contactgrid,double *grams){
 int failed=0;
 // Reuse only the substrate quadrature. Gap motion, deformation or a
 // different wetness field invalidates the affected tile, even mid-cut.
 // As with deposit(), one exposure owns this workspace at a time.
 struct Patch {
  vector<D3> top,points;
  vector<double> wetness,wet,area,limit;
 };
 static array<Patch,12> patches;
 #pragma omp parallel num_threads(4) reduction(+:failed)
 {
  thread_local vector<double> buf(S*8);
  #pragma omp for schedule(dynamic,1)
  for(int k=0;k<12;k++){
   if(!g[k])continue;
   auto h=depth+k*S,T=tempgrid+k*S;
   auto p=contactgrid+k*S;
   auto &q=patches[k];
   auto top=tops+4225*k;auto glaze=wetness+4225*k;
   if(q.top.empty() || !equal(q.top.begin(),q.top.end(),top) ||
      !equal(q.wetness.begin(),q.wetness.end(),glaze)){
    q.top.assign(top,top+4225);q.wetness.assign(glaze,glaze+4225);
    q.points.resize(S);q.wet.resize(S);q.area.assign(S,0.);q.limit.resize(S);
    contact(top,glaze,q.points.data(),q.wet.data(),q.area.data());
    capacities(q.points.data(),q.area.data(),q.limit.data(),buf.data());
   }
   copy(q.points.begin(),q.points.end(),p);
   auto area=q.area.data();
   double mass=0,heat=0;int start=(k/4)*N*W+(k%4)*N;
   for(int y=0;y<L;y++)for(int x=0;x<L;x++){
    int l=y*L+x,i=start+y*W+x;
    h[l]=film[i];T[l]=temperature[i];mass+=h[l]*area[l];heat+=h[l]*area[l]*T[l];
   }
   double scale=g[k]/mass;
   for(int l=0;l<S;l++)h[l]*=scale;
   heat*=scale;
   relax(h,T,q.limit.data(),area,q.wet.data(),buf.data());
   double m=0,e=0;
   for(int l=0;l<S;l++){m+=area[l]*h[l];e+=area[l]*h[l]*T[l];}
   if(!(abs(m-g[k])<1e-6 && abs(e-heat)<1e-6)){failed++;continue;}
   grams[k]=m;
   sizes[k*2+1]=compress(h,T,p,origin+3*k,faces+k*6*N*N,points+k*3*S,temp+k*S,tone+k*3*S,sizes+2*k);
  }
 }
 return failed;
}
