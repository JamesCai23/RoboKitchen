// Common supported-body solve, before thermal exchange. The spoon, fracture,
// vessel flow, confinement and handoff contacts use the coupled substep loop.
#include <algorithm>
#include <cmath>
using std::min;
using std::max;
extern "C" void supported(int n, double* p, double* v, const double* mass,
    const double* floor_z, double* force, double* peak, double* work,
    double* normal, double* a) {
    constexpr double dt=1./240., g=9.81;
    for (int s=0;s<12;++s) {
        a[2]=std::clamp(.37*(a[3]-a[0])-.017*a[1],-.18,.18);
        a[1]+=dt*a[2]/.00026;
        a[0]+=dt*a[1];
        for (int j=0;j<n;++j) {
            const int k=3*j;
            force[k]=force[k+1]=force[k+2]=0.;
            v[k+2]-=dt*g;
            for(int i=k;i<k+3;++i) p[i]+=dt*v[i];
            normal[j]=0.;
            if (p[k+2]<=floor_z[j]) {
                double impulse=max(0.,-v[k+2])*mass[j];
                normal[j]=impulse/dt;
                a[4]+=max(0.,impulse-mass[j]*g*dt);
                p[k+2]=floor_z[j];
                v[k+2]=max(0.,v[k+2]);
                v[k]*=.73;
                v[k+1]*=.73;
            }
        }
    }
}

// The same force/impulse loop as Batch.step for non-cutting motion.
// A changing cup, plate or transfer gets one substep back at a time.
struct Vec {double x,y,z;};
static double norm(Vec a){return std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);}
static double radial(double x,double y){return std::sqrt(x*x+y*y);}
static void candidates(Vec *p,Vec *v,const double *pan,const bool *held,
                    const bool *hot,int *pairs){
    for(int i=0;i<28;i++){
        double x=p[i].x-pan[0],y=p[i].y-pan[1],r=radial(x,y),limit=i<18?.095:.085;
        if(r>limit && r<.117 && p[i].z<1.041 && !held[i]){
            x/=r;y/=r;
            p[i].x-=(r-limit)*x;p[i].y-=(r-limit)*y;
            double out=max(0.,x*v[i].x+y*v[i].y);
            v[i].x-=out*x;v[i].y-=out*y;
        }
    }
    // Select all candidates BEFORE projecting any of the pairs.
    for(int i=0;i<18;i++)if(hot[i])for(int j=i+1;j<18;j++)if(hot[j]){
        double r=radial(p[i].x-p[j].x,p[i].y-p[j].y);
        if(r<.038 && r>.0001){
            int n=++pairs[0];
            pairs[2*n-1]=i;
            pairs[2*n]=j;
        }
    }
}

extern "C" int driven(int steps,int n,int spoon,int knife,int count,const int *ids,
    const Vec *target,Vec *p,Vec *v,const double *m,const double *floor,
    Vec *force,double *peak,double *work,double *normal,double *held_s,
    const double *pan,int *pairs,double *toss,double *angle,
    const bool *held,const bool *hot,double mass,double *a,double *dry) {
    constexpr double h=1./240., g=9.81;
    for(int s=0;s<steps;s++){
        a[2]=std::clamp(.37*(a[3]-a[0])-.017*a[1],-.18,.18);
        a[1]+=h*a[2]/.00026;
        a[0]+=h*a[1];
        for(int i=0;i<n;i++)force[i]={};
        for(int k=0;k<count;k++){
            int i=ids[k];
            Vec acc={1900*(target[k].x-p[i].x)-78*v[i].x,
                     1900*(target[k].y-p[i].y)-78*v[i].y,
                     1900*(target[k].z-p[i].z)-78*v[i].z+g};
            double limit=i==knife?150.:(i==spoon?57.:32.);
            double scale=min(1.,limit/max(.001,norm(acc)));
            Vec f={acc.x*m[i]*scale,acc.y*m[i]*scale,acc.z*m[i]*scale};
            force[i]=f;held_s[i]+=h;
            a[5]=max(a[5],norm(v[i]));
            peak[i]=max(peak[i],norm(f));
            work[i]+=h*(f.x*v[i].x+f.y*v[i].y+f.z*v[i].z);
            v[i].x+=h*f.x/m[i];v[i].y+=h*f.y/m[i];v[i].z+=h*f.z/m[i];
        }
        if(count)a[6]=p[ids[0]].x;
        for(int i=0;i<n;i++)v[i].z-=h*g;
        auto &q=p[spoon],&u=v[spoon];
        double x=q.x-pan[0],y=q.y-pan[1];
        if(q.z-pan[2]<.036 && x*x+y*y<.0115 && mass>0){
            double drag=.62+min(1.,mass/250),fx=-u.x*drag,fy=-u.y*drag;
            double speed=std::hypot(u.x,u.y);
            a[7]+=speed/12;a[8]+=h*std::hypot(fx,fy)*speed;a[6]=q.x;
            double sx=0,sy=0;
            for(int i=0;i<18;i++)if(hot[i]){
                double dx=p[i].x-q.x,dy=p[i].y-q.y,r=max(.00001,radial(dx,dy));
                double w=max(.035-r,0.),px=dx/r*(180*w),py=dy/r*(180*w);
                v[i].x+=h*px/m[i];v[i].y+=h*py/m[i];sx+=px;sy+=py;
                toss[i]+=w*h;
            }
            fx-=sx;fy-=sy;
            for(int i=18;i<28;i++){
                double dx=p[i].x-q.x,dy=p[i].y-q.y,w=max(0.,1-(dx*dx+dy*dy)/.005);
                v[i].x+=h*w*(u.x-v[i].x)*28;v[i].y+=h*w*(u.y-v[i].y)*28;
                angle[i-18]+=w*h*10*speed;
            }
            a[9]=std::hypot(fx,fy);u.x+=h*fx/m[spoon];u.y+=h*fy/m[spoon];
        }
        bool moving=a[7]>0;
        double excess=0;
        for(int i=0;i<n;i++){
            p[i].x+=h*v[i].x;p[i].y+=h*v[i].y;p[i].z+=h*v[i].z;
            normal[i]=0;
            if(p[i].z<=floor[i]){
                double impulse=max(0.,-v[i].z)*m[i];
                normal[i]=impulse/h;excess+=max(0.,impulse-m[i]*g*h);
                p[i].z=floor[i];v[i].z=max(0.,v[i].z);
                double friction=held[i]?.86:.73;
                v[i].x*=friction;v[i].y*=friction;
            }
            if(i<28 && (std::abs(v[i].x)>.0001 || std::abs(v[i].y)>.0001))moving=true;
        }
        a[4]+=excess;
        pairs[0]=0;
        if(moving)candidates(p,v,pan,held,hot,pairs);
        // One-way counter reaction after the empty ladle is clear. Keep
        // every resolved substep, including the first impact of a body.
        if(dry)for(int i=0;i<n;i++){
            *dry++=p[i].x;*dry++=p[i].y;*dry++=p[i].z;*dry++=normal[i];
        }
        // Return immediately for ordered constraints. Resume with their impulses.
        if(pairs[0])return s+1;
    }
    return steps;
}

// Integrate the same 105 x 312 material quadrature as finish.footprints.
// Only the local material coordinates and the polar angle coefficients
// are fixed. Recompute each footprint when dose, mass or stir changes.
extern "C" void rotate_grid(int n,const double *x,const double *y,const double *angular,
    double twist,double *uv){
    for(int k=0;k<n;k++){
        double angle=-twist*angular[k],co=std::cos(angle),sn=std::sin(angle);
        uv[k*2]=x[k]*co-y[k]*sn;
        uv[k*2+1]=x[k]*sn+y[k]*co;
    }
}
extern "C" void layer_grid(int n,const double *uv,
    const double *area,const double *xy,const double *width,
    const double *mass,double *scale,double *layers){
    double integral[2]={};
    for(int k=0;k<n;k++){
        double u=uv[k*2],v=uv[k*2+1];
        for(int j=0;j<2;j++){
            double a=(u-xy[j*2])/width[j],b=(v-xy[j*2+1])/width[j];
            double dx=.92*a+.21*b,dy=1.09*b;
            double shape=0;
            if(mass[j]>0 && dx*dx+dy*dy<1.116*1.116){
                double ripple=std::sin(5*b+2*a)*std::cos(7*a-2*b)+.45*std::cos(13*b+5*a);
                double f=std::clamp((1-std::hypot(dx,dy)+.079*ripple)/(j?.48:.62),0.,1.);
                shape=f*f*(3-2*f)*(1+(j?.16:.063)*ripple);
                integral[j]+=shape*area[k];
            }
            layers[k*2+j]=shape;
        }
    }
    for(int j=0;j<2;j++)scale[j]=mass[j]*.001/max(1.e-15,integral[j]);
    for(int k=0;k<n*2;k++)layers[k]*=scale[k%2];
}

// Frontmost dairy, meal and broth, evaluated together on that same grid.
extern "C" void surface_layers(int n,const double *density,const double *base,
    const double *temp,const double *palette,const double *color,double green,
    double *rgb,double *visible,double *enthalpy){
    constexpr double leaf[]={.04,.132,.013};
    for(int k=0;k<n;k++,palette+=12){
        double milk=density[2*k],nut=density[2*k+1];
        double y=1-std::exp(-milk/2.15),m=1-std::exp(-nut/3.9);
        double w0=(1-y)*(1-m),w1=y*(1-m);
        visible[k]=w0*temp[0]+w1*temp[1]+m*temp[2];
        enthalpy[k]=base[k]*temp[0]+(milk*temp[1]+nut*temp[2]);
        double h=green*palette[4];
        for(int c=0;c<3;c++){
            double v=palette[c]+color[c]*palette[3];
            v=v*(1-h)+leaf[c]*h;
            rgb[3*k+c]=(v*w0+palette[5+c]*w1+palette[8+c]*m)*palette[11];
        }
    }
}
