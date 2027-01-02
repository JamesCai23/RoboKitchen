// Straight-line versions of pool89's slab, reservoir and bounded handle equations.
// Position, velocity and rotation are read-only. PhysX owns all rigid motion.
#include <algorithm>
#include <cmath>
using namespace std;
extern "C" void transfer(const double *pos, double dt, double power, double *bath,
 const double *mass, const double *width, double *T, double *coag, double *peak,
 double *cover, double *immersed, double *quenched, double *film, double *loss,
 const double *hotLocation,const double *coldLocation) {
    double &th=bath[0], &tc=bath[1], &gh=bath[2], &gc=bath[3];
    double Qh=0,Qc=0, gainH=0,gainC=0,drained=0, exH=0,exC=0;
    const double level[]={hotLocation[2]+gh/1e6/(M_PI*.1*.1),coldLocation[2]+gc/1e6/(M_PI*.103*.103)};
    for(int i=0;i<12;i++){
        const double half=width[i]*6, area=mass[i]/(1.055e6*half);
        for(int b=0;b<2;b++){
            const double *c=b?coldLocation:hotLocation;
            double x=pos[3*i]-c[0], y=pos[3*i+1]-c[1];
            cover[b*12+i]=(sqrt(x*x+y*y)<(b?.103:.1)-.004)?
              clamp((level[b]-pos[3*i+2]+half)/(2*half),0.,1.):0.;
        }
        const double h=cover[i], c=cover[12+i], wet=max(h,c);
        immersed[i]+=dt*(h>.5); quenched[i]+=dt*(c>.5);
        int k=6*i;
        double fh=area*920*h*(th-T[k]),fc=area*730*c*(tc-T[k]);
        Qh+=fh; Qc+=fc;
        double flux[6]={fh+fc+area*10*(1-wet)*(21-T[k])};
        for(int l=0;l<5;l++){
            double f=.48*area/width[i]*(T[k+l]-T[k+l+1]);
            flux[l]-=f; flux[l+1]+=f;
        }
        double sum=0;
        for(int l=0;l<6;l++,k++){
            T[k]+=dt*flux[l]/(mass[i]*3.56/6);
            peak[k]=max(peak[k],T[k]);
            coag[k]+=(1-coag[k])*(-expm1(-dt*.035*exp(clamp((T[k]-60)/6,-16.,6.))));
            sum+=coag[k];
        }
        double target=mass[i]*.055*(sum/6), change=target-loss[i];
        loss[i]=target;
        exH+=change*h; exC+=change*c;drained+=change*(1-wet);
        double g=max(0.,.23-film[i])*wet*(-expm1(-dt*6));
        double d=film[i]*(1-wet)*(-expm1(-dt*.65));
        film[i]+=g-d;
        gainH+=g*(h/(wet+1e-15))-d*h;
        gainC+=g*(c/(wet+1e-15))-d*c;
        drained+=d*(1-wet);
    }
    gh+=exH; gc+=exC;
    double cap=gh*4.18+443;
    th+=(power-1.7*(th-21)-Qh)*dt/cap;
    double excess=max(0.,th-100)*cap;
    th=min(100.,th);
    bath[6]=excess/(2257*dt); bath[4]+=excess/2257; gh-=excess/2257;
    tc+=(1.1*(21-tc)-Qc)*dt/(4.18*gc);
    gh-=gainH; gc-=gainC; bath[5]+=drained;
}

static inline double dot(const double *v,const double *w){
    return v[0]*w[0]+v[1]*w[1]+v[2]*w[2];
}
extern "C" void handles(double dt,double t,int dock,int fork,double payload,double supported,
 const long *id, const double *goal,const double *previous,const double *angles,
 const double *mass,const double *inertia,const double *kp,const double *kd,
 const double *position,const double *velocity,const float *pose,
 double *force,double *moment,double *records){
    // TOOLS followed by CUPS, with application at the measured body centre.
    for(int i=0;i<12;i++){
        if(i==1 && dock) continue;
        int j=id[i];
        const double *p=position+3*j,*v=velocity+6*j;
        double *f=force+3*j,*tau=moment+3*j,*out=records+9*i;
        double demand[3],effort[3];
        for(int k=0;k<3;k++){
            int u=3*i+k;
            double target=(i==1||i==2||i==4||i==5)? previous[u]+t*(goal[u]-previous[u]):goal[u];
            double comp=(k==2?9.81*mass[j]:0.);
            if(i==2||i==4||i>=6)comp-=f[k];
            double a=(i==5 && k==2 && fork)?2350*(target-p[k])-94*v[k]:1250*(target-p[k])-67*v[k];
            demand[k]=(mass[j]+(i==1?payload:0.))*a+comp;
            if(i==1 && k==2)demand[k]+=supported;
        }
        double fac=min(1.,(i==1?24.:15.)/max(1e-12,sqrt(dot(demand,demand))));
        for(int k=0;k<3;k++){demand[k]*=fac; f[k]+=demand[k];}
        if(!out[2])copy(p,p+3,out+3);
        out[0]=max(out[0],sqrt(dot(demand,demand)));out[1]+=dot(demand,v)*dt;out[2]+=dt;
        const float *q=pose+7*j+3;
        double s=sin(angles[i]*.5),c=cos(angles[i]*.5);
        double r[3]={-c*q[0]-s*q[2],s*q[3]-c*q[1],-c*q[2]+s*q[0]},w=c*q[3]+s*q[1];
        double norm=sqrt(dot(r,r));
        double scale=2*atan2(norm,abs(w))*((w>0)-(w<0))/max(norm,1e-14);
        for(int k=0;k<3;k++)effort[k]=inertia[3*j+k]*(kp[i]*(r[k]*scale)-kd[i]*v[k+3]);
        double limit=min(1.,.18/max(sqrt(dot(effort,effort)),1e-12));
        for(int k=0;k<3;k++){effort[k]*=limit;tau[k]+=effort[k];}
        if(dot(effort,effort)>1e-18){
            out[6]=max(out[6],sqrt(dot(effort,effort)));out[7]+=dot(effort,v+3)*dt;out[8]+=dt;
        }
    }
}

// Material coordinates are fixed. The current exposure's coagulation terms,
// load, deposits and neighboring body positions are read on every call.
extern "C" void albedo(int count,const double *raw,const double *band,
                       double outer,double internal,float *rgb){
    const double white[3]={.96,.905,.818};
    for(int i=0;i<count;++i){
        double a=clamp(outer*band[i]+internal,0.,.91);
        for(int k=0;k<3;k++)
            rgb[3*i+k]=float(raw[3*i+k]*(1-a)+white[k]*a);
    }
}
extern "C" void lamina(int n,const double *base,const double *free_edge,
    const double *pos,int j,const double *height,const double *radius,
    double wet,double load,double *out){
    const double *leaf=pos+3*(j+12);
    for(int i=0;i<n;++i){
        double free=free_edge[i];
        out[3*i]=base[3*i]; out[3*i+1]=base[3*i+1];
        out[3*i+2]=base[3*i+2]*((1-.74*free*min(1.,wet/.32))/(1+24*load*(1-free)));
    }
    for(int k=0;k<12;k++){
        const double *p=pos+3*k;
        double dz=p[2]-.247*height[k/2]-leaf[2];
        double a=p[0]-leaf[0],b=p[1]-leaf[1];
        if(dz<=-.001 || dz>=.016 || sqrt(a*a+b*b)>=.084) continue;
        for(int i=0;i<n;i++){
            double x=leaf[0]+base[3*i]-p[0],y=leaf[1]+base[3*i+1]-p[1];
            double edge=sqrt(x*x+y*y)-.95*radius[k/2];
            out[3*i+2]=min(out[3*i+2],dz-.00015+max(edge,0.)*.86);
        }
    }
    for(int i=0;i<n;++i)out[3*i+2]=max(out[3*i+2],-.00105);
}

// Reduce the two required sets of rows directly in the native CPU contact buffers.
// Keep every patch and substep. Contact points remain available for the observation.
extern "C" int reactions(int rows,int cols,int bite,int size,double h,
 const long *food,const float *force,const float *normal,const unsigned *count,
 const unsigned *first,double *plate,double *tines){
    for(int i=0;i<rows;i++) {
        for(int k=(i==bite?0:cols-1);k<cols;k++){
            int ix=i*cols+k;
            unsigned n=count[ix],a=first[ix];
            if(!n)continue;
            if(a>=unsigned(size) || n>unsigned(size)-a)return 0;
            double z=0;
            for(unsigned j=a;j<a+n;j++)z+=double(force[j])*normal[3*j+2];
            double load=abs(z)*h/.05;
            if(i==bite)tines[k]+=load;
            if(k==cols-1)plate[food[i]]+=load;
        }
    }
    return 1;
}

// Apply the conserved parcel impulses, buoyancy, film and exudate to the
// measured bodies. The same arrays carry work and peak loads to the logger.
extern "C" void loads(double dt,double time,int basket,int dock,int n,
 const long *food,const double *mass,const double *pos,const double *vel,
 const double *water,const double *loss,const double *film,const unsigned char *held,
 double *first,double *last,double *chill,double *f,double *wet,double *fill,double *payload,
 double bore) {
    double kg=0,supported=0;
    for(int i=0;i<12;i++){
        int j=food[i]; const double *p=pos+3*j,*v=vel+6*j;
        double h=water[i],c=water[i+12],w=h+c;
        if(h>.5){if(first[i]<0)first[i]=time-dt;last[i]=time;}
        if(c>.5 && chill[i]<0)chill[i]=time-dt;
        if(w>.001){
            double a=mass[j]*w;
            double b[3]={a*(-4*v[0]),a*(-4*v[1]),a*(9.81*.93-4*v[2])};
            double scale=min(1.,.35/max(1e-12,sqrt(dot(b,b))));
            for(int k=0;k<3;k++){b[k]*=scale;f[3*j+k]+=b[k];}
            double *log=wet+6*i;
            if(!log[2])copy(p,p+3,log+3);
            log[0]=max(log[0],sqrt(dot(b,b)));log[1]+=dot(b,v)*dt;log[2]+=dt;
        }
        const double *q=pos+3*basket;
        double x=p[0]-q[0],y=p[1]-q[1],z=p[2]-q[2];
        if(!held[i] && z>.001 && z<.027 && sqrt(x*x+y*y)<bore){
            double m=mass[j]+.001*(film[i]-loss[i]);
            kg+=m;supported+=m-.93*w*mass[j];
        }
    }
    for(int i=0;i<n;i++){
        double *row=fill+6*i;
        int j=int(row[0]);
        for(int k=0;k<3;k++)f[3*j+k]+=row[k+1];
        row[4]+=dot(row+1,vel+6*j)*dt;row[5]+=dt;
    }
    for(int i=0;i<12;i++)f[3*food[i]+2]+=.00981*(loss[i]-film[i]);
    payload[0]=kg;payload[1]=dock?0.:9.81*supported;
}

// One momentum balance on the just-fetched native velocities. Preserve both
// the integrated response and the final substep value used by the drop trace.
extern "C" void impulse(int n, double h, const double *mass, const double *force,
    const double *before, const double *after, double *instant, double *total) {
    for (int j=0; j<n; ++j) {
        for (int k=0; k<3; ++k) {
            int i=3*j+k;
            double free_v=before[6*j+k]+h*(force[i]/mass[j]+(k==2 ? -9.81 : 0.));
            instant[i]=mass[j]*(after[6*j+k]-free_v*(1-.06*h));
            total[i]+=instant[i];
        }
    }
}

// The tensors come from the same completed PhysX fetch. Copy to owned
// feedback storage and integrate that substep's impulse in one call.
extern "C" int fetched(int n, double h, const float *transforms, const float *velocities,
    float *tf, double *pos, const double *mass, const double *force,
    const double *before, double *after, double *instant, double *total) {
    for(int j=0;j<n;j++) {
        copy_n(transforms+7*j,7,tf+7*j);
        for(int i=0;i<3;i++){
            double x=transforms[7*j+i];
            if(!isfinite(x))return 0;
            pos[3*j+i]=x;
        }
        copy_n(velocities+6*j,6,after+6*j);
    }
    impulse(n,h,mass,force,before,after,instant,total);
    return 1;
}

// One command interval binds the unchanged array descriptors. All numeric
// inputs below are current-substep state, including velocity and jaw slip.
struct ServiceData {
    int n,basket,dock,fork,fills,bite,tool;
    const double *pos;
    const float *tf;
    double *force,*moment;
    const long *hand;
    const double *goal,*prev,*angles,*mass,*inertia,*kp,*kd;
    double *record;
    const long *food;
    const unsigned char *held;
    double *first,*last,*chill,*wet,*fill,*payload;
    const double *off;
    double *log,*water;
    const double *grams,*width;
    double *T,*coag,*peak,*cover,*immersed,*quenched,*film,*loss;
    const double *hot,*cold;
    double bore;
};
extern "C" int service(const ServiceData &a,double h,double frac,double time,double power,
                       const double *v,const double *slip) {
    fill_n(a.force,3*a.n,0.);
    fill_n(a.moment,3*a.n,0.);
    if (a.bite>=0) {
        const int j=a.bite,k=a.tool;
        const double *x=a.pos+3*j,*u=v+6*j;
        double d[3],force[3],tau[3],*q=a.log;
        for (int c=0;c<3;++c) {
            d[c]=a.pos[3*k+c]+a.off[c]-x[c];
            force[c]=a.mass[j]*(2100*d[c]+68*(v[6*k+c]-u[c])+(c==2?9.81:0.));
            tau[c]=a.inertia[3*j+c]*(-1600*slip[c]-57*u[c+3]);
        }
        if (sqrt(dot(d,d))>.006) return 0;
        q[3]=min(.82,max(.085,a.mass[j]*60));
        double scale=min(1.,q[3]/max(sqrt(dot(force,force)),1e-12));
        for (auto &f:force) f*=scale;
        const double load=sqrt(dot(force,force));
        double limit=min(.002,.009*max(.05,load));
        scale=min(1.,limit/max(sqrt(dot(tau,tau)),1e-12));
        for (int c=0;c<3;++c) {
            int b=(c+1)%3,r=(c+2)%3;
            tau[c]*=scale;
            a.force[3*j+c]+=force[c];
            a.force[3*k+c]-=force[c];
            a.moment[3*j+c]+=tau[c];
            a.moment[3*k+c]-=tau[c]+(a.off[b]*force[r]-a.off[r]*force[b]);
        }
        if (q[2]==0.) {copy_n(x,3,q+4);q[9]=limit;}
        q[0]=max(q[0],load);q[1]+=dot(force,u)*h;q[2]+=h;
        q[7]=max(q[7],sqrt(dot(tau,tau)));q[8]+=dot(tau,u+3)*h;
    }
    double muscle[36];
    for(int i=0;i<12;i++) copy_n(a.pos+3*a.food[i],3,muscle+3*i);
    transfer(muscle,h,power,a.water,a.grams,a.width,a.T,a.coag,a.peak,a.cover,
             a.immersed,a.quenched,a.film,a.loss,a.hot,a.cold);
    loads(h,time,a.basket,a.dock,a.fills,a.food,a.mass,a.pos,v,a.cover,a.loss,a.film,
          a.held,a.first,a.last,a.chill,a.force,a.wet,a.fill,a.payload,a.bore);
    handles(h,frac,a.dock,a.fork,a.payload[0],a.payload[1],a.hand,a.goal,a.prev,a.angles,
            a.mass,a.inertia,a.kp,a.kd,a.pos,v,a.tf,a.force,a.moment,a.record);
    return 1;
}
