// 480 Hz compliant parallel grip and native contact impulse work.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdint>
using I=std::int64_t;
constexpr double dt=1./480, tray=.056;
inline double bound(double x,double cap){return std::max(-cap,std::min(x,cap));}
extern "C" void grip(void** a,int count,int hold,double carry,int curved,double phase,double span,
                       int turned,double rot0,double rot1){
    const auto ids=(I*)a[0],ix=(I*)a[1];
    auto target=(double*)a[2],theta=(double*)a[3],ext=(double*)a[4],work=(double*)a[5],maxF=(double*)a[6];
    auto mass=(double*)a[7],inertia=(double*)a[8],ctr=(double*)a[9];
    auto dest=(double*)a[10],v=(double*)a[11],peak=(double*)a[12],start=(double*)a[13],end=(double*)a[14];
    auto d=(mjData*)a[15];
    double u=phase*phase*(3.-2.*phase);
    for(int n=0;n<count;++n){
        int i=ids[n];double error=0.,force=0.;
        double m=mass[i];
        if(i==hold)m+=carry*.10;
        for(int j=0;j<3;++j){
            int k=3*i+j;
            double vel=0.;
            if(curved){
                int p=3*n+j;
                target[k]=start[p]+(end[p]-start[p])*u;
                vel=(end[p]-start[p])*(6*phase*(1.-phase)/span);
            }
            double delta=target[k]-dest[k];
            double acc=6800*delta+145*(vel-v[k]);
            if(j==2)acc+=9.81;
            double f=m*acc;
            if(i==hold && j==2)f+=carry*.9*9.81;
            ext[k]=f;
            error+=delta*delta;force+=f*f;
        }
        double scale=std::min(1.,(i<30?2.8:i<34?26.:58.)/std::max(1.e-9,std::sqrt(force)));
        double energy=0.,f2=0.;
        for(int j=0;j<3;++j){
            int k=3*i+j;
            ext[k]*=scale;
            energy+=ext[k]*v[k];f2+=ext[k]*ext[k];
        }
        maxF[i]=std::max(maxF[i],std::sqrt(f2));
        work[i]+=energy*dt;
        *peak=std::max(*peak,std::sqrt(error));
        if(i<30 && i!=22 && i!=29){
            int q=ix[i*3]+3;
            if(turned)theta[i]=rot0+(rot1-rot0)*u;
            double torque=bound(inertia[i]*(4225*(theta[i]-d->qpos[q])-122*d->qvel[q]),.019);
            d->qfrc_applied[q]=torque;
            ctr[i]=torque;
            work[i]+=dt*torque*d->qvel[q];
        }
    }
}
extern "C" void sound(const mjModel* m,const mjData* d, const I* actor,const I* liner,
   const double* velocity,double* snd,double* supports){
    std::fill(supports,supports+8,0.);
    if(!d->ncon)return;
    const double world[3]={0.,0.,0.};
    double f[6];
    for(int k=0;k<d->ncon;++k){
        const mjContact& c=d->contact[k];
        int g0=c.geom[0],g1=c.geom[1];
        I u=actor[g0],v=actor[g1];
        int support=-1;
        for(int j=0;j<2;++j){
            if((g0==liner[j] && v==30+j)||(g1==liner[j] && u==30+j))support=j;
        }
        if(support>=0){
            mj_contactForce(m,d,k,f);
            double weight=f[0]*std::abs(c.frame[2]);
            supports[4*support]+=weight;
            for(int j=0;j<3;++j)supports[4*support+1+j]+=weight*c.pos[j];
            continue;
        }
        const double *a=u==36?world:velocity+3*u,*b=v==36?world:velocity+3*v;
        double rel[3]={};
        for(int j=0;j<3;++j)for(int h=0;h<3;++h)rel[j]+=c.frame[3*j+h]*(b[h]-a[h]);
        if(!(rel[0]<-.004 || std::max(std::abs(rel[1]),std::abs(rel[2]))>.004))continue;
        mj_contactForce(m,d,k,f);
        if(rel[0]<-.004)snd[0]+=std::max(0.,-f[0]*rel[0])*dt;
        snd[4]+=std::max(0.,-f[1]*rel[1]-f[2]*rel[2]-.0007)*dt;
    }
}

// The actuator state and the two load cells are live contiguous buffers.
// Gather one pre-step position and velocity per actor; the same velocity
// samples drive grip damping, pad work and the post-solve microphone.
extern "C" void prepare(void **a, const double *home, int count, int hold, double carry,
                       int curved,double start,double span,int turned,double rot0,double rot1){
    auto d=(mjData*)a[15];
    const auto ix=(I*)a[1];
    auto p=(double*)a[10],v=(double*)a[11];
    for(int k=0;k<108;++k){
        p[k]=home[k]+d->qpos[ix[k]];
        v[k]=d->qvel[ix[k]];
    }
    std::fill((double*)a[4],(double*)a[4]+108,0.);
    if(count){
        double phase=curved?std::min(1.,(d->time-start+1./960)/span):0.;
        grip(a,count,hold,carry,curved,phase,span,turned,rot0,rot1);
    }
}
extern "C" int feet(void **a,const I *pan,const double *pad,double *normal,double *hit){
    auto d=(mjData*)a[15];
    auto p=(double*)a[10],v=(double*)a[11],f=(double*)a[4];
    int count=0;
    for(int j=0;j<2;++j){
        int q=pan[j],k=90+3*j;
        double prior=normal[j]; normal[j]=0.;
        double x=p[k]-pad[3*j], y=p[k+1]-pad[3*j+1];
        double depth=d->qpos[q]-(p[k+2]-pad[3*j+2]);
        if(depth<=0. || std::abs(x)>=.12 || std::abs(y)>=.11)continue;
        double closing=d->qvel[q]-v[k+2];
        double N=std::max(0.,3800*depth+20*closing);
        if(!prior && N>0. && closing>.0005){
            auto ptr=hit+6*count++;
            ptr[0]=j;ptr[1]=N;ptr[2]=closing;
            ptr[3]=pad[3*j]+x;ptr[4]=pad[3*j+1]+y;ptr[5]=pad[3*j+2]+d->qpos[q];
        }
        normal[j]=N;
        d->qfrc_applied[q]-=N;
        f[k+2]+=N;
        for(int h=0;h<2;++h)f[k+h]-=bound(17*v[k+h],.57*N);
    }
    return count;
}
extern "C" void advance(const mjModel *m, mjData *d,const I *actor,const I *liner,void **a,
                        const I *pan,double *reading,double *peaks,double *drive,double *supports){
    const auto ix=(I*)a[1];
    for(int k=0;k<108;++k)d->qfrc_applied[ix[k]]=((double*)a[4])[k];
    mj_step(m,d);
    for(int j=0;j<2;++j)reading[j]=-3400*d->qpos[pan[j]]/9.81*1000-185;
    for(int k=0;k<108;++k)peaks[0]=std::max(peaks[0],std::abs(d->qvel[ix[k]]));
    for(int i=0;i<d->ncon;++i){
        const auto &c=d->contact[i];
        if(-c.dist>peaks[1]){
            peaks[1]=-c.dist;peaks[2]=c.geom[0];peaks[3]=c.geom[1];
        }
    }
    sound(m,d,actor,liner,(double*)a[11],drive,supports);
}

// Bulk receipt for the control record. Preserve the full contact list,
// including weak contacts above the original reporting floor.
extern "C" int contacts(const mjModel *m,const mjData *d,double *out, int capacity){
    if(capacity<d->ncon)return -1;
    int n=0;
    for(int k=0;k<d->ncon;++k){
        double f[6];
        mj_contactForce(m,d,k,f);
        if(f[0]<.00001)continue;
        const auto &c=d->contact[k];
        out[0]=c.geom[0]; out[1]=c.geom[1];
        out[2]=f[0]; out[3]=std::sqrt(f[1]*f[1]+f[2]*f[2]);
        std::copy(c.pos,c.pos+3,out+4);
        out[7]=c.dist;
        out+=8; ++n;
    }
    return n;
}

// Evaluate both gasket contacts on exactly the same pre-integration p,v
// as the gripper and load cells. Return a bit mask only on the snap edge.
extern "C" int gaskets(void **a, uint8_t *clips, double *compression,
                        double *spring, double *load){
    const auto p=(double*)a[10],v=(double*)a[11];
    auto f=(double*)a[4];
    int edges=0;
    for(int j=0;j<2;++j){
        int base=90+3*j;
        double b[3];
        for(int k=0;k<3;++k)b[k]=p[base+6+k]-p[base+k];
        double gap=b[2]-tray;
        if(std::abs(b[0])>.003 || std::abs(b[1])>.003 || gap>.0024){
            clips[j]=0;
            compression[j]=0.;
            continue;
        }
        compression[j]=std::max(0.,.0015-gap);
        if(!clips[j] && gap<.00017 && f[base+8]<-5.){
            clips[j]=1;
            edges|=1<<j;
            load[j]=-f[base+8];
        }
        b[2]-=tray-.001;
        for(int k=0;k<3;++k){
            int i=base+k;
            double force=k==2?std::min(9.,2700.*compression[j]):0.;
            if(clips[j])force-=bound(b[k]*4500.+14.*(v[i+6]-v[i]),11.);
            f[i+6]+=force;
            f[i]-=force;
            if(k==2)spring[j]=force;
        }
    }
    return edges;
}
