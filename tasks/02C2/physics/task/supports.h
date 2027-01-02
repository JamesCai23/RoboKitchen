// A 2 mm cell has 8 x 8 conservative footprint bits. A quad enters
// the cell once, with both of its original triangles in the same record.
// Keep insertion order for exact equal-height contacts.
constexpr int pitch=112;
int fine(double x){return max(0,min(8*pitch-1,int((x+.112)*4000.)));}
int cell(double x){return fine(x)>>3;}
V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
struct Surface {
 struct Quad {int i[4],owner;};
 vector<Quad> faces;
 vector<V> vertices;
 struct Entry {uint64_t mask;float high;int id;};
 struct Page {
   Entry entries[12];
   int next=-1,count=0;
   double top=-1e20;
   Page(){}
 };
 struct Bucket {double top=-1e20;int first=-1,last=-1;bool used=false;};
 vector<Page> pages;
 vector<Bucket> grid;
 double min_z;
 Surface():grid(pitch*pitch){faces.reserve(120000);vertices.reserve(180000);pages.reserve(48000);}
 vector<int> used;

 void reset(double z,V* q,int n,int count) {
   min_z=z;faces.clear();vertices.clear();pages.clear();
   for(int i:used)grid[i]=Bucket{};
   used.clear();
   for(int k=0;k<count;k++,q+=n){
     double x0=q->x,x1=x0,y0=q->y,y1=y0;
     for(int i=1;i<n;i++){x0=min(x0,q[i].x);x1=max(x1,q[i].x);y0=min(y0,q[i].y);y1=max(y1,q[i].y);}
     for(int j=cell(y0-.013);j<=cell(y1+.013);j++)for(int i=cell(x0-.013);i<=cell(x1+.013);i++){
        int l=pitch*j+i;
        if(!grid[l].used){used.push_back(l);grid[l].used=true;}
     }
   }
 }
 void quads(V* v,int count,int* f,int n,int owner){
  int base=vertices.size();
  if(!v)v=vertices.data()+base-count,base-=count;
  else vertices.insert(vertices.end(),v,v+count);
  for(int j=0;j<n;j++,f+=4){
   V a=v[f[0]],b=v[f[1]],c=v[f[2]],d=v[f[3]];
   double high=max(max(a.z,b.z),max(c.z,d.z))+1.e-10;
   if(high<min_z)continue;
   int x0=fine(min(min(a.x,b.x),min(c.x,d.x))-1e-10);
   int x1=fine(max(max(a.x,b.x),max(c.x,d.x))+1e-10);
   int y0=fine(min(min(a.y,b.y),min(c.y,d.y))-1e-10);
   int y1=fine(max(max(a.y,b.y),max(c.y,d.y))+1e-10);
   int k=faces.size();
   for(int y=y0>>3;y<=y1>>3;y++){
    uint64_t rows=(~0ULL<<(8*max(0,y0-8*y))) & (~0ULL>>(8*max(0,8*y+7-y1)));
    for(int x=x0>>3;x<=x1>>3;x++){
     auto& bucket=grid[pitch*y+x];if(!bucket.used)continue;
     if(k==int(faces.size()))faces.push_back({{base+f[0],base+f[1],base+f[2],base+f[3]},owner});
     bucket.top=max(bucket.top,high);
     if(bucket.last<0 || pages[bucket.last].count==12){
       int id=pages.size();
       if(bucket.last<0)bucket.first=id;
       else pages[bucket.last].next=id;
       bucket.last=id;pages.emplace_back();
     }
     auto& page=pages[bucket.last];page.top=max(page.top,high);
     uint64_t cols=((255<<max(0,x0-8*x)) & (255>>max(0,8*x+7-x1)))*0x0101010101010101ULL;
     // Round the broad-phase ceiling outward. Final intersections are doubles.
     page.entries[page.count++]={rows&cols,float(high+1e-7),k};
    }
   }
  }
 }
};
