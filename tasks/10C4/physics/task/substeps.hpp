// The cut faces are held fixed only within a control tick, as in the
// original coupling. Index the original 3 x 3 search once. Reject a
// candidate only if its conservative disk cannot reach the query bin.
struct Bed {
 struct Cell {unsigned char n,items[80];};
 Cell cells[1024];
 double ox,oy;
 const double *pieces;
 double radius;
 void prepare(int count,const double *objects,double rad){
   pieces=objects;radius=rad;
   int head[1024],next[80];fill_n(head,1024,-1);
   ox=pieces[0]-.36;oy=pieces[1]-.36;
   for(int i=0;i<count;i++){
     const double* m=pieces+6*i;
     int h=int((m[0]-ox)*40)+32*int((m[1]-oy)*40);
     if(h<0||h>=1024)continue;
     next[i]=head[h];head[h]=i;
   }
   for(int a=1;a<31;a++)for(int e=1;e<31;e++){
      Cell &cell=cells[a+32*e];cell.n=0;
      for(int j=a-1;j<=a+1;j++)for(int k=e-1;k<=e+1;k++){
         for(int m=head[j+32*k];m>=0;m=next[m]){
           const double* p=pieces+6*m;
           double reach=.012501+1.415*(p[5]+rad);
           if(abs(ox+(a+.5)*.025-p[0])<=reach&&abs(oy+(e+.5)*.025-p[1])<=reach)
             cell.items[cell.n++]=m;
         }
      }
   }
 }
 void apply(int n,V*x,V*v,const double*env){
   for(int k=0;k<n;k++){
     const double* b=env+10*k;
     if(b[4]!=.065)continue;
     for(int i=k*N;i<(k+1)*N;i++){
       V &q=x[i];
       if(q.z>b[2]+.026)continue;
       int a=int((q.x-ox)*40),e=int((q.y-oy)*40);
       if(a<=0||a>=31||e<=0||e>=31)continue;
       auto &cell=cells[a+32*e];
       for(int j=0;j<cell.n;j++){
          const double* p=pieces+6*cell.items[j];
          if(q.z>=p[2]+radius)continue;
          double dx=q.x-p[0],dy=q.y-p[1];
          if(abs(dx*p[3]+dy*p[4])<p[5]+radius && abs(dy*p[3]-dx*p[4])<p[5]+radius){
             q.z=p[2]+radius;v[i].z=max(0.,v[i].z);
          }
       }
     }
   }
 }
};
extern "C" decltype(::carbonara_plate_step) vessel;
extern "C" void substeps(int n,V* x,V* v,V* goal,double* grip,double* env,double hydration,double film,double dt,
 const double* times,double* out,double* fork,double* link,double* stat,double* radii,
 int steps,int plated,int winding,int relocate,const double* dest,int objects,const double* pieces,double rad,
 int pads,double* frame,double* jaw){
   static thread_local Bed bed;
   if(objects)bed.prepare(objects,pieces,rad);
   auto solve=plated ? ::carbonara_plate_step : vessel;
   for(int i=0;i<steps;i++){
      if(relocate)for(int k=0;k<n;k++)if(link[8*k]>0)copy_n(dest,10,env+10*k);
      if(winding&&objects)bed.apply(n,x,v,env);
      solve(n,x,v,goal,grip,env,hydration,film,dt,times[i],out,fork+(winding?11*i:0),link,stat,radii);
      if(!winding&&objects)bed.apply(n,x,v,env);
      if(pads)jaws(n,x,v,frame+6*i,radii,dt,jaw);
   }
}
