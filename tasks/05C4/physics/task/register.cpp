// Project only visible chuck surfaces, using the native renderer's exact
// instance and depth as the visibility decision. Metric depth in camera axes.
#include "sensor.cpp"
namespace {
struct MetricPoint {
 double x,y,z;
 MetricPoint operator-(MetricPoint b)const{return {x-b.x,y-b.y,z-b.z};}
 MetricPoint operator+(MetricPoint b)const{return {x+b.x,y+b.y,z+b.z};}
 MetricPoint operator*(double a)const{return {x*a,y*a,z*a};}
 double dot(MetricPoint b)const{return x*b.x+y*b.y+z*b.z;}
};
struct HitBounds {
 int left=288, right=-1, top=162, bottom=-1;
 void include(int x,int y) {
  left=min(left,x); right=max(right,x);
  top=min(top,y); bottom=max(bottom,y);
 }
};
// Minimize metric distance to the actual native hit. A plane intersection
// along a grazing ray amplifies sub-micrometre depth rounding on a cut face.
double closest_on_face(MetricPoint ab,MetricPoint ac,MetricPoint hit,
                       double bb,double bc,double cc,double determinant,
                       double& v,double& w) {
 const double hb=hit.dot(ab),hc=hit.dot(ac);
 v=(cc*hb-bc*hc)/determinant;w=(bb*hc-bc*hb)/determinant;
 if(v>=0&&w>=0&&v+w<=1){
  auto delta=hit-ab*v-ac*w;return delta.dot(delta);
 }
 double best=1e30;
 auto edge=[&](double bv,double bw,double ev,double ew) {
  auto start=ab*bv+ac*bw,dir=ab*(ev-bv)+ac*(ew-bw);
  double den=dir.dot(dir);
  double s=den>0?clamp((hit-start).dot(dir)/den,0.,1.):0.;
  auto delta=hit-start-dir*s;double d=delta.dot(delta);
  if(d<best){best=d;v=bv+s*(ev-bv);w=bw+s*(ew-bw);}
 };
 edge(0,0,1,0);edge(0,0,0,1);edge(1,0,0,1);
 return best;
}
}
extern "C" void measure(Mesh* meshes, Src* src,int* f,float* state,float* cam,
 unsigned short *field,float* depth,float* error,float* layer,int count,float dx,float dy,
 const unsigned char* same_geometry,unsigned short* previous_mesh,float* coordinates,
 const V* const* loaded) {
 const int width=288,height=162;
 V center={cam[0],cam[1],cam[2]},eye=V{cam[4],cam[5],cam[6]}.norm();
 V right=V{0,0,1}.cross(eye).norm(),down=right.cross(eye);
 float scale=width/cam[3];
 vector<HitBounds> bounds(count);
 vector<unsigned char> search(width*height,0);
 for(int j=0;j<width*height;j++){
  const int id=field[j*3+2];
  const unsigned short previous=previous_mesh[j];
  previous_mesh[j]=id;
  if(id==0||id>count||meshes[id-1].k!=2)continue;
  auto* hit=coordinates+4*j;  // native range, material depth, perimeter fraction, metric residual
  const int body=meshes[id-1].id;
  if(same_geometry[id-1] && id==previous && depth[j]==hit[0] && std::isfinite(hit[3])){
   layer[j]=hit[1];error[j]=hit[3];
   field[3*j]=lroundf(100*(273.15f+tissue(state+122*body,hit[1],hit[2],20,80)));
  }else{
   hit[0]=depth[j];hit[3]=INFINITY;
   search[j]=1;bounds[id-1].include(j%width,j/width);
  }
 }
 for(int m=0;m<count;m++) {
  const auto& box=bounds[m];
  auto a=meshes[m];if(a.k!=2||box.right<box.left)continue;
  float* s=state+122*a.id;
  vector<MetricPoint> projected(a.last-a.first);
  for(int i=a.first;i<a.last;++i){
   V u=src[i].v;
   if(loaded[m])u=loaded[m][i-a.first];
   else {u.x*=1-.05f*s[15];u.y*=1-.07f*s[15];u.z*=1-.06f*s[15];}
   V v=V{s[0]+s[3]*u.x+s[4]*u.y+s[5]*u.z,s[1]+s[6]*u.x+s[7]*u.y+s[8]*u.z,s[2]+s[9]*u.x+s[10]*u.y+s[11]*u.z}-center;
   projected[i-a.first]={right.dot(v),down.dot(v),2.-double(eye.dot(v))};
  }
  for(int j=a.begin;j<a.end;j++){
   int i0=f[j*3],i1=f[j*3+1],i2=f[j*3+2];
   auto p=projected[i0-a.first],q=projected[i1-a.first],r=projected[i2-a.first];
   constexpr double tolerance=.0004;
   int l=max(box.left,int(ceil(144-dx+(min({p.x,q.x,r.x})-tolerance)*scale)));
   int u=min(box.right,int(floor(144-dx+(max({p.x,q.x,r.x})+tolerance)*scale)));
   int t=max(box.top,int(ceil(81-dy+(min({p.y,q.y,r.y})-tolerance)*scale)));
   int b=min(box.bottom,int(floor(81-dy+(max({p.y,q.y,r.y})+tolerance)*scale)));
   if(l>u||t>b)continue;
   const double near_z=min({p.z,q.z,r.z})-1.e-11, far_z=max({p.z,q.z,r.z})+1.e-11;
   auto x=q-p,y=r-p;double xx=x.dot(x),xy=x.dot(y),yy=y.dot(y);
   double det=xx*yy-xy*xy;
   if(det<=1e-28)continue;
   for(int row=t;row<=b;row++)for(int col=l;col<=u;col++){
    int k=row*width+col;
    if(!search[k] || field[k*3+2]!=m+1)continue;
    const double z=depth[k], best=error[k];
    if(z+best<near_z||z-best>far_z)continue;
    MetricPoint hit={(col-144.+dx)/scale-p.x,(row-81.+dy)/scale-p.y,depth[k]-p.z};
    double v,w;
    double d2=closest_on_face(x,y,hit,xx,xy,yy,det,v,w);
    if(d2>double(error[k])*error[k])continue;
    error[k]=float(sqrt(d2));
    float level=20*sat(src[i0].layer*(1-v-w)+src[i1].layer*v+src[i2].layer*w);
    layer[k]=level;
    float rim=sat(src[i0].rim*(1-v-w)+src[i1].rim*v+src[i2].rim*w);
    coordinates[4*k+1]=level;coordinates[4*k+2]=rim;coordinates[4*k+3]=error[k];
   }
  }
 }
 // All candidate triangles for a pixel share its native mesh ID. Only
 // the closest actual hit supplies the temperature on this exposure.
 for(int j=0;j<width*height;j++){
  if(!search[j]||!std::isfinite(error[j]))continue;
  auto* hit=coordinates+4*j;
  float* s=state+122*meshes[field[3*j+2]-1].id;
  field[3*j]=lroundf(100*(273.15f+tissue(s,hit[1],hit[2],20,80)));
 }
}

// Replicator returns interleaved RGBA. Pack exactly the first three bytes.
extern "C" void pack(const unsigned char *rgba,unsigned char *rgb,int n) {
 for(int i=0;i<n;++i) {
  rgb[3*i]=rgba[4*i];rgb[3*i+1]=rgba[4*i+1];rgb[3*i+2]=rgba[4*i+2];
 }
}

extern "C" int assign(unsigned short* field,const unsigned int* ids, const float* depth,const unsigned short* table,int rows,const unsigned short* temperatures,int first,int last){
 int count=0;
 for(int i=0;i<288*162;i++){
  unsigned int id=ids[i];if(id>=rows||!(depth[i]>0)||!isfinite(depth[i]))continue;
  unsigned short body=table[id*2];if(body==0)continue;
  field[i*3]=temperatures[body];field[i*3+1]=body;field[i*3+2]=table[id*2+1];
  count+=body>=first && body<=last;
 }
 return count;
}
