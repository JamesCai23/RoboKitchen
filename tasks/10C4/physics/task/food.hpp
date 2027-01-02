// Strict evaluation matches the staged elementwise operations and the two
// ordered add.at passes. Keep the velocity and displacement Jacobi buffers
// distinct until every pair has been evaluated.
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
struct XY {double x,y;};
extern "C" void spread(int n,XY *p,XY *v,const double *r,const double *center,double limit,
                       int steps,int tools,const V *tool) {
 struct Pair {int a,b;XY dx,dv;};
 static thread_local vector<Pair> list;
 for(int step=0;step<steps;++step){
    for(int i=0;i<n;i++){
       for(int t=0;t<tools;++t){
          double x=p[i].x-tool[t].x,y=p[i].y-tool[t].y;
          double len=max(1e-10,sqrt(x*x+y*y));
          double depth=max(0.,r[i]+tool[t].z-len);
          if(!depth)continue;
          x/=len;y/=len;
          p[i].x+=x*depth;p[i].y+=y*depth;
          double dv=min(0.,x*v[i].x+y*v[i].y);
          v[i].x-=dv*x;v[i].y-=dv*y;
       }
       double x=p[i].x-center[0],y=p[i].y-center[1];
       double dist=max(1e-10,sqrt(x*x+y*y));
       if(dist>limit){
          p[i]={center[0]+x*(limit/dist),center[1]+y*(limit/dist)};
          v[i].x*=.25;v[i].y*=.25;
       }
    }
    list.clear();
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
       double x=p[i].x-p[j].x,y=p[i].y-p[j].y;
       double d2=x*x+y*y,rest=r[i]+r[j]+.00025;
       if(d2>=rest*rest)continue;
       double len=sqrt(d2);
       if(len<1.e-10){x=1;y=0;}else{x/=len;y/=len;}
       double dp=(rest-len)*.47;
       double dv=min(0.,x*(v[i].x-v[j].x)+y*(v[i].y-v[j].y))*.36;
       list.push_back({i,j,{x*dp,y*dp},{x*dv,y*dv}});
    }
    if(list.empty())break;
    for(auto &q:list){
       p[q.a].x+=q.dx.x;p[q.a].y+=q.dx.y;
       v[q.a].x-=q.dv.x;v[q.a].y-=q.dv.y;
    }
    for(auto &q:list){
       p[q.b].x-=q.dx.x;p[q.b].y-=q.dx.y;
       v[q.b].x+=q.dv.x;v[q.b].y+=q.dv.y;
    }
 }
}

extern "C" void hermite(int n,const V *rods,V *out){
 for(int k=0;k<n;k++){
   const V *p=rods+k*N;
   V *q=out+k*(4*N-3);
   V d[N-1],v[N];
   for(int j=0;j<N-1;j++){q[j]=p[j];d[j]=p[j+1]-p[j];}
   v[0]=d[0];v[N-1]=d[N-2];q[4*N-4]=p[N-1];
   for(int j=1;j<N-1;j++)v[j]=(d[j]+d[j-1])*.5;
   for(int m=1;m<=3;m++){
     double t=m*.25;
     for(int j=0;j<N-1;j++)q[m*(N-1)+j]=p[j]+d[j]*t*t*(3-2*t)+(v[j]*(1-t)-v[j+1]*t)*(t*(1-t));
   }
 }
}
#pragma GCC pop_options
