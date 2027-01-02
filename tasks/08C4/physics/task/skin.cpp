// Same tessellation, seeds, cells and optical laws as shapes.py. Only
// material coordinates are cached. Positions, pigment, normals and T are live.
struct F3 {float x,y,z;};
static F3 asF(V a){return {float(a.x),float(a.y),float(a.z)};}
static V asV(F3 a){return {a.x,a.y,a.z};}
static F3 pigment(V a){return asF({max(.001,a.x),max(.001,a.y),max(.001,a.z)});}
static V mul(V a,V b){return {a.x*b.x,a.y*b.y,a.z*b.z};}
struct MeatPattern {V raw,delta;double grain,shade;};
extern "C" void pork_skin(Node *base,Vessel *pot,int count,int *ix,MeatPattern *grid,double *variation,F3 *pos,F3 *col,float *temp,F3 *normals){
 for(int i=0;i<count;i++){
   Node &a=base[ix[i]];bool fat=variation[2*i];double toast=variation[2*i+1];
   double dry=sat(3.5*a.loss/a.m0),oil=sat(a.oil/a.m0*10),sauce=sat(a.coat/a.m0*4);
   V lean=(fat?V{.97,.74,.60}:V{.74,.192,.147})*(1-a.set)+(fat?V{.9,.69,.45}:V{.70,.448,.309})*a.set;
   V crust=fat?V{.62,.35,.17}:V{.37,.167,.086};
   V tint=V{1,1,1}*(1-.035*oil)-V{.042,.156,.23}*sauce;
   int o=a.owner;
   for(int j=i*120;j<(i+1)*120;j++){
    auto &q=grid[j];V p=(q.raw+q.delta*dry)*a.r+a.p;
    if(o==PORK||o==WOK||o==DISH){
      Vessel &b=pot[o];V x=b.local(p);
      x.z=max(x.z,b.floor(min(b.R,sqrt(x.x*x.x+x.y*x.y)))+.00005);p=b.world(x);
    }
    pos[j]=asF(p);temp[j]=a.surf;
    double brown=sat(a.brown*(1+toast-.66*q.grain));
    col[j]=pigment(mul((lean*(1-brown)+crust*brown)*q.shade,tint));
   }
   for(int row=0;row<10;++row){
    int l=i*120+row*12;
    for(int x=0;x<12;++x){
      V across=asV(pos[l+(x+1)%12])-asV(pos[l+(x+11)%12]);
      V along=asV(pos[l+x+(row==9?0:12)])-asV(pos[l+x-(row?12:0)]);
      V w=cross(across,along);
      normals[l+x]=asF(w*(1./max(1.e-10*(row&&row!=9?2.:1.),w.norm())));
    }
   }
 }
}
struct NoodlePattern{double parent,r,shine;};
extern "C" void egg_skin(Node *base,V *f,int count,int *spans,NoodlePattern *table,F3 *pos,F3 *col,float *temp,F3 *normals){
 int j=0;
 V path[512],edge[512],smooth[256],slope[256];
 double cs[9],sn[9];for(int x=0;x<9;x++){cs[x]=cos(x*2*pi/9.);sn[x]=sin(x*2*pi/9.);}
 for(int i=0;i<count;i++){
   int m=spans[i],size=m*2-1;
   if(m<2||m>256)abort();
   for(int u=0;u<m;u++){
     smooth[u]=(u==0||u==m-1)?f[u]:f[u+1]*.19+f[u]*.62+f[u-1]*.19;
     slope[u]=(f[min(u+1,m-1)]-f[max(u-1,0)])*(u&&u<m-1?.5:1.);
     path[2*u]=smooth[u];
     if(u)path[2*u-1]=(smooth[u]+smooth[u-1])*.5+(slope[u-1]-slope[u])*.125;
   }
   f+=m;
   for(int u=0;u<size;u++)edge[u]=dir(path[min(u+1,size-1)]-path[max(u-1,0)]);
   V seed=edge[0],a={abs(seed.x),abs(seed.y),abs(seed.z)};
   V side=dir(cross(seed,(a.x<=min(a.y,a.z))?V{1,0,0}:a.y<=a.z?V{0,1,0}:V{0,0,1}));
   for(int u=0;u<size;++u,j++){
    V p=path[u],e=edge[u],bend=(edge[min(u+1,size-1)]-edge[max(u-1,0)])*(u&&u<size-1?.5:1.);
    if(u)side=dir(side-e*e.dot(side));
    V top=cross(e,side);auto &pat=table[j];
    Node &node=base[int(pat.parent)];
    double wet=sat(node.water/node.m0),coat=sat(node.coat/node.m0*4.7),oil=sat(node.oil/node.m0*12.);
    double radius=pat.r*(1+.38*wet+.046*coat);
    V color=(V{.985,.788,.339}-V{.006,.037,.065}*wet-V{.026,.109,.081}*coat)*(pat.shine*(1-.044*oil));
    V sum;
    for(int x=0;x<9;x++){
      V d=side*(radius*1.075*cs[x])+top*(radius*.89*sn[x]);
      double inner=max(0.,dir(d).dot(bend)),film=sat(coat*(.55+.72*inner)+.32*oil);
      int l=j*9+x;
      pos[l]=asF(p+d*(1+.14*coat*inner));sum=sum+asV(pos[l]);
      col[l]=pigment(mul(color,V{1,1,1}-V{.033,.146,.283}*film));temp[l]=node.surf;
    }
    for(int x=0;x<9;x++){
      V radial=asV(pos[j*9+x])-sum*(1./9);
      V across=asV(pos[j*9+(x+1)%9])-asV(pos[j*9+(x+8)%9]);
      normals[j*9+x]=asF(dir(cross(across,cross(radial,across))));
    }
   }
 }
}
struct Ring {double u,v;V raw;};
struct Curve {double ix[4],wt[4],cell,sides;};
extern "C" void produce_skin(Node *base,int count,int *spans,Curve *params,Ring *pattern,F3 *pos,F3 *col,float *temp){
 int j=0,idx=0;
 for(int i=0;i<count;i++){
   V path[256];
   int m=spans[i];if(m<2||m>256)abort();
   for(int u=0;u<m;u++){
     auto &q=params[j+u];V center;
     for(int l=0;l<4;++l)center=center+base[int(q.ix[l])].p*q.wt[l];
     path[u]=center;
   }
   for(int u=0;u<m;u++,j++){
     V e=dir(path[min(u+1,m-1)]-path[max(u-1,0)]);
     V side=dir({e.y,-e.x,0}),up=cross(e,side);
     auto &q=params[j];Node &node=base[int(q.cell)];double f=1-.076*node.wet;
     for(int l=0;l<4;l++)f-=.12*base[int(q.ix[l])].set*q.wt[l];
     for(int x=0;x<int(q.sides);x++,idx++){
       auto &r=pattern[idx];pos[idx]=asF(path[u]+side*r.u+up*r.v);
       col[idx]=pigment(r.raw*f);temp[idx]=node.surf;
     }
   }
 }
}
extern "C" void project(const F3* vertices,int count,float *tr,float *camera,float* screen){
 for(int i=0;i<count;++i){
   float x=vertices[i].x-camera[0],y=vertices[i].y-camera[1],z=vertices[i].z-camera[2];
   float d=x*tr[2]+y*tr[5]+z*tr[8];
   screen[3*i+2]=d;
   screen[3*i]=(x*tr[0]+y*tr[3]+z*tr[6])/max(.000001f,d)+143.375f;
   screen[3*i+1]=(x*tr[1]+y*tr[4]+z*tr[7])/max(.000001f,d)+80.375f;
 }
}
extern "C" void box(const F3* vertices,int count,float* bounds){
 V low( {1.e6,1.e6,1.e6} ),high({-1.e6,-1.e6,-1.e6});
 for(int i=0;i<count;i++){V x=asV(vertices[i]);low={min(x.x,low.x),min(x.y,low.y),min(x.z,low.z)};high={max(x.x,high.x),max(x.y,high.y),max(x.z,high.z)};}
 F3* result=(F3*)bounds;result[0]=asF(low);result[1]=asF(high);
}

// The authored float3 buffers are contiguous and immutable per exposure.
// As in project(), reject an entire draw only when every vertex is
// behind the near plane, or when the whole front-facing projected range
// is outside the sampled grid. An in-bounds vertex settles this early.
extern "C" int in_view(const F3 *screen, int count){
 bool front=false, near=false;
 bool left=true, right=true, above=true, below=true;
 for(int i=0;i<count;i++){
   const F3 &p=screen[i];
   front |= (p.z>=.012f);
   near |= (p.z<=.012f);
   left &= (p.x<0); right &= (p.x>287);
   above &= (p.y<0); below &= (p.y>161);
   if(front && (near || !(left || right || above || below)))return 1;
 }
 return 0;
}

extern "C" int same(const void *a,const void *b,int bytes){
 return memcmp(a,b,bytes)==0;
}
