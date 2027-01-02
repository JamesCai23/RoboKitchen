// One index for both loads on the current 97 support samples per strand.
// The 10 mm bins only prune queries. Apply the original disk/rounded footprint
// tests to all candidates, including the full quarter-span Hermite samples.
extern "C" void support(int n,const V *pts,int m,const V *objects,const double *c,const double *s,
                        const double *f,double *top,int g,const V *chips,double *heights) {
 constexpr int W=64;
 int head[W*W];fill_n(head,W*W,-1);
 static thread_local vector<int> next;
 next.resize(n);
 auto cell=[](double x){return int(floor(x*100.))&(W-1);};
 for(int i=0;i<n;i++){
   int id=cell(pts[i].x)+W*cell(pts[i].y);
   next[i]=head[id];head[id]=i;
 }
 for(int j=0;j<m+g;j++){
   V q=j<m?objects[j]:chips[j-m];
   int u=cell(q.x),v=cell(q.y);
   for(int a=u-1;a<=u+1;a++)for(int b=v-1;b<=v+1;b++){
     int id=(a&(W-1))+W*(b&(W-1));
     for(int i=head[id];i>=0;i=next[i]){
       double x=pts[i].x-q.x,y=pts[i].y-q.y;
       if(j>=m) {
         if(x*x+y*y<=.0026*.0026)heights[j-m]=max(heights[j-m],pts[i].z+.0014);
       } else if(x*x+y*y<=.0094*.0094) {
         double dx=max(0.,abs(x*c[j]+y*s[j])-f[j]+.0005);
         double dy=max(0.,abs(y*c[j]-x*s[j])-f[j]+.0005);
         double rr=dx*dx+dy*dy;
         if(rr<.00198*.00198)top[j]=max(top[j],pts[i].z+sqrt(.00198*.00198-rr)-.0005);
       }
     }
   }
 }
}

// Pepper grains rest on the highest quarter-span sample within 2 mm.
extern "C" void pepper(int n,const V *pts,int m,const V *grains,double *z) {
 // 4 mm bins. A 2 mm disk can only touch the centre bin and its
 // immediate neighbours. Preserve the exact support test on every hit.
 constexpr int W=64;
 int head[W*W];fill_n(head,W*W,-1);
 static thread_local vector<int> next;
 next.resize(n);
 auto cell=[](double x){return int(floor(x*250.))&(W-1);};
 for(int j=0;j<n;j++){
    int h=cell(pts[j].x)+W*cell(pts[j].y);
    next[j]=head[h];head[h]=j;
 }
 for(int i=0;i<m;i++){
    int a=cell(grains[i].x),b=cell(grains[i].y);
    for(int u=a-1;u<=a+1;u++)for(int v=b-1;v<=b+1;v++){
       int h=(u&(W-1))+W*(v&(W-1));
       for(int j=head[h];j>=0;j=next[j]){
          double dx=pts[j].x-grains[i].x,dy=pts[j].y-grains[i].y;
          if(dx*dx+dy*dy<.002*.002)z[i]=max(z[i],pts[j].z+.00187);
       }
    }
 }
}
