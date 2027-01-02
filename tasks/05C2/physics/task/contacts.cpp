// 05C2. Same 240 Hz pressure, tangential history and steel contact laws as close96.
// World translation is exclusively advanced by the live PhysX rigid body tensors.
#include <algorithm>
#include <cmath>
#include <cstring>
using std::min; using std::max;
constexpr int N=32, basket=N, spoon=N+2;
constexpr double dt=1./240.;
struct V{
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double a)const{return {x*a,y*a,z*a};}
    V operator/(double a)const{return {x/a,y/a,z/a};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double length()const{return sqrt(dot(*this));}
    double radius()const{return sqrt(x*x+y*y);}
    V clip(double cap)const{return *this*min(1.,cap/max(1.e-9,length()));}
};
struct R{
    V x,y,z;
    V forward(V a)const{return {x.dot(a),y.dot(a),z.dot(a)};}
    V inv(V a)const{return x*a.x+y*a.y+z*a.z;}
};
struct Dish{V c;double r,R,h;};
struct V2{double x,y;};
inline V stick(V a,V t,double cap,V n) {
    return (a-n*a.dot(n)-t*(145.*dt)).clip(cap);
}
inline double pressure(double d,double v,double k,double c,double cap,double w) {
    return d>0 ? std::clamp((k*d-c*v)/(1.+(k*dt+c)*dt*w),0.,cap):0.;
}
extern "C" void forces(void **arg,int separated,int fold,int count,double tiltvel) {
    int a=0;
#define TAKE(T,k) auto k=static_cast<T*>(arg[a++])
    TAKE(V,p);TAKE(V,v);TAKE(V,f);TAKE(double,m);TAKE(V,axes);TAKE(double,rad);
    TAKE(V,offset);TAKE(double,sign);TAKE(double,damage);TAKE(double,landed);
    TAKE(bool,cut);TAKE(bool,hold);TAKE(R,rot);TAKE(V,angle);TAKE(V,spin);
    TAKE(double,C);TAKE(V,shear);TAKE(double,slide);TAKE(V,ws);TAKE(V,walls);
    TAKE(V2,bs);TAKE(V,support);TAKE(double,load);TAKE(double,imm);TAKE(double,sfx);
    TAKE(V,centres);TAKE(Dish,dishes);TAKE(V,steel);TAKE(R,turn);
    TAKE(double,gap);TAKE(double,peak);TAKE(V,J);TAKE(double,total);TAKE(bool,carry);
    TAKE(double,slipm);TAKE(double,work);TAKE(double,maxspeed);TAKE(double,foldpeak);
    TAKE(double,core);TAKE(double,soft);TAKE(double,margin);TAKE(V,bearing);TAKE(double,out);
    TAKE(double,ground);TAKE(double,damping);
#undef TAKE
    bool plated[N],bath[N]; double rr[N],film[N],sum[N]={};
    V wall[N]={},twist[N]={};
    std::fill(C,C+N*N,0.);
    std::fill(load,load+3,0.);
    std::fill(carry,carry+N,false);
    for(int i=0;i<N;i++){
        plated[i]=(p[i]-dishes[1].c).radius()<dishes[1].R+.009 ||
                  (p[i]-dishes[2].c).radius()<dishes[2].R+.009;
        bath[i]=(p[i]-centres[0]).radius()<.142;
        rr[i]=rad[i]*(1-.18*damage[i]);
        double *w=landed+i*7+3;
        film[i]=min(1.,(w[0]+w[1]+w[2])/2.82);
    }
    auto extent=[&](int i,V n){
        V d=rot[i].inv(n),u=axes[i];
        V h={max(0.,d.x*u.x*sign[i]),d.y*u.y,d.z*u.z};
        return (h.length()-d.x*offset[i].x)*(1+.032*film[i]);
    };
    // Preserve pair iteration order and the two scatter-add reductions.
    V other[N]={},otherTwist[N]={};
    double collision=0.,frictionloss=0.;
    for(int i=0;i<N;i++)for(int j=i+1;j<N;j++){
        int ij=i*N+j;
        V old=shear[ij];shear[ij]={};
        if(i/2==j/2&&!cut[i/2]) continue;
        V d=p[j]-p[i];
        double r=rr[i]+rr[j],near=r+(separated?.022:.006);
        double dd=d.dot(d);
        if(dd>=near*near)continue;
        double dist=max(.00001,sqrt(dd));
        V n=d/dist;
        double ai=0.,aj=0.;
        if(separated){ai=extent(i,n);aj=extent(j,n*(-1.));r=ai+aj;}
        else if(i/2==j/2 && fabs(angle[i].y-angle[j].y)<.6 && n.x>.82)r=2*fabs(offset[i].x)+.00048;
        double depth=r-dist;
        if(depth<=0.)continue;
        V dv=v[j]-v[i]; double speed=dv.dot(n);
        V slip=dv-n*speed;
        bool stable=plated[i]&&plated[j];
        double pr=pressure(depth,speed,645,1.27,4.2,stable?1/m[i]+1/m[j]:0.);
        if(fold&&pr>0){
            V sliding=slip+spin[j].cross(n*(-aj))-spin[i].cross(n*ai);
            slide[ij]+=sliding.length()*dt;
        }
        V drag=(slip*.64).clip(pr*.34), pair=n*pr-drag;
        if(stable){
            V spring=stick(old,slip,.34*pr,n);
            shear[ij]=spring;
            V traction=(spring-slip*.38).clip(.34*pr);
            pair=n*pr+traction;drag=spring-traction;
            frictionloss+=max(0.,-traction.dot(slip))*dt;
        }
        f[i]=f[i]-pair;other[j]=other[j]+pair;
        C[ij]=C[j*N+i]=pr;
        sum[i]+=pr;sum[j]+=pr;
        V torque=n.cross(drag)*dt/(m[i]*rad[i]*.57);
        twist[i]=twist[i]+torque;otherTwist[j]=otherTwist[j]+torque;
        collision+=pr*max(0.,-speed);
    }
    sfx[1]+=collision*dt;sfx[2]+=max(0.,frictionloss);
    double fb=0.,fr=0.;
    for(int i=0;i<N;i++){
        f[i]=f[i]+other[i];
        spin[i]=spin[i]+twist[i]+otherTwist[i];
        V u=v[i],b=p[i]-centres[1];
        double base=bath[i]?p[basket].z:.91;
        if(fabs(b.x)<.18&&fabs(b.y)<.145)base=centres[1].z;
        bool regions[3];
        for(int k=0;k<3;k++){
            auto dish=dishes[k]; int id=k*N+i;
            V d=p[i]-dish.c;
            double dist=max(d.radius(),1.e-7);
            walls[id]={};
            regions[k]=dist<dish.R+.009;
            if(!regions[k]){ws[id]={};continue;}
            base=dish.c.z;
            double slope=(dish.R-dish.r)/dish.h,s=sqrt(1+slope*slope);
            V n=V{-d.x/dist,-d.y/dist,slope}/s;
            double overlap=(dist-dish.r-d.z*slope)/s+rr[i];
            if(separated)overlap+=extent(i,n*(-1.))-rr[i];
            if(overlap<=0||p[i].z>=dish.c.z+dish.h+.009){ws[id]={};continue;}
            double vn=n.dot(u), pr=pressure(overlap,vn,735,2.05,4.,k?1/m[i]:0.);
            V t=u-n*vn;
            if(k)ws[id]=stick(ws[id],t,.4*pr,n);
            V traction=k?(ws[id]-t*.82).clip(.4*pr):(t*(-1.4)).clip(.4*pr);
            walls[id]=n*pr+traction;
            wall[i]=wall[i]+walls[id];
            f[i]=f[i]+walls[id];
            // Static tangential springs can return stored work. Only opposing
            // work excites friction sound. Keep the signed force on the body.
            sfx[1]+=pr*max(0.,-vn)*dt;sfx[2]+=max(0.,-t.dot(traction))*dt;
            load[k]+=walls[id].z;
        }
        ground[i]=base;
        double R=separated?extent(i,{0.,0.,-1.}):rr[i];
        R=!cut[i/2]?axes[i].z:R*(1.-.39*damage[i]);
        double vz=u.z-(bath[i]?v[basket].z:0.);
        double pr=pressure(base+R-p[i].z,vz,780,2.32,6.8,plated[i]?1./m[i]:0.);
        V t={u.x,u.y,0.};
        V spring=(V{bs[i].x,bs[i].y,0.}-t*(145.*dt)).clip(plated[i]?.53*pr:0.);
        bs[i]={spring.x,spring.y};
        V traction=plated[i]?(spring-t*.68).clip(.53*pr):(t*(-1.12)).clip(.53*pr);
        support[i]={traction.x,traction.y,pr};
        f[i]=f[i]+support[i];
        for(int k=0;k<3;k++)if(regions[k])load[k]+=pr;
        if(bath[i])fb+=pr;
        double contact=pr+sum[i]+wall[i].length();
        if(!hold[i])f[i]=f[i]-u*min(1.12,6*contact);
        sfx[1]+=pr*max(0.,-vz-.043)*dt;fr+=max(0.,-traction.dot(t));
        V rolling=traction-spring;
        spin[i].x+=rolling.y*dt/(m[i]*rr[i]*.58);
        spin[i].y-=rolling.x*dt/(m[i]*rr[i]*.58);
        f[i].z+=imm[i]*m[i]*9.81/1.08;
        f[i]=f[i]-u*(imm[i]*m[i]*5.);
        damping[i]=4.2+min(94.,145.*contact);
    }
    f[basket].z-=fb;sfx[2]+=fr*dt;
    // Search both steel sheets, handle and rolled lip in their own coordinates.
    V reaction={};out[0]=0.;
    for(int i=0;i<N;i++){
        V rel=p[i]-p[spoon],local=turn->inv(rel);
        if(fabs(local.x)>=.073||local.y<=-.068||local.y>=.19||local.z<=-.035||local.z>=.185)continue;
        if(local.length()>=.076&&!(local.y>.003&&fabs(local.z-local.y+.024)<.054&&fabs(local.x)<.044))continue;
        V ax=axes[i]*(1.+.033*film[i]),normal={},contact={};
        double best=1.,r=min({ax.x,ax.y,ax.z});
        for(int j=0;j<count;j++){
            V d=steel[j]-local;
            if(d.dot(d)>=.033*.033)continue;
            V arm=turn->forward(d),x=rot[i].inv(arm)+offset[i];
            V u={x.x/ax.x,x.y/ax.y,x.z/ax.z};
            double radial=(u.length()-1.)*r, plane=-sign[i]*x.x;
            double dist=max(radial,plane);
            if(dist>=best)continue;
            best=dist;contact=arm;
            normal=radial>plane?V{u.x/ax.x,u.y/ax.y,u.z/ax.z}:V{-sign[i],0.,0.};
        }
        if(best>.00035)continue;
        V n=rot[i].forward(normal)*(-1.)/max(normal.length(),1.e-8);
        V arm=rel+contact;
        V dv=v[i]+spin[i].cross(contact)-v[spoon]-V{0.,tiltvel,0.}.cross(arm);
        double vn=n.dot(dv),pr=std::clamp(1090*(.00035-best)-4.6*vn,0.,4.6);
        V slip=dv-n*vn,drag=(slip*(-3.5)).clip(.44*pr),push=n*pr+drag;
        f[i]=f[i]+push;f[spoon]=f[spoon]-push;
        out[0]-=arm.cross(push).y;
        gap[i]=min(gap[i],best);peak[i]=max(peak[i],pr);
        J[i]=J[i]+push*dt;total[i]+=pr*dt;carry[i]=pr>0;
        out[1]=max(out[1],-best);
        sfx[1]+=pr*max(0.,-vn)*dt;sfx[2]-=slip.dot(drag)*dt;
        if(fold){
            if(pr>0.){
                double speed=slip.length();
                slipm[i]+=speed*dt;work[i]-=slip.dot(drag)*dt;
                maxspeed[i]=max(maxspeed[i],speed);reaction=reaction-n*pr;
                foldpeak[i]=max(foldpeak[i],pr);
            }
            spin[i]=spin[i]+contact.cross(drag)*dt/(m[i]*rad[i]*rad[i]*1.4);
            double yield=std::clamp(3.55-.042*(core[i]-23)*soft[i],.6,4.2);
            if(pr>0.)margin[i]=min(margin[i],yield-pr);
            damage[i]=min(.94,damage[i]+max(0.,pr-yield)*dt*6.5);
        }
    }
    *bearing=*bearing+(reaction-*bearing)*.32;
}

// Emit the two original sheets and the exact retained-film partition, with
// the same area quadrature and Beer-Lambert response used by Salad63.film.
struct F{float x,y,z;};
struct Quad{int a,b,c,d;};
extern "C" void surface104(void **p,int n,int edge,int nfaces,int skinfaces,int first,int end){
    auto xyz=(V*)p[0], normal=(V*)p[1],color=(V*)p[2];
    auto area=(double*)p[3],relief=(double*)p[4],w=(double*)p[5],soft=(double*)p[6];
    auto spread=(double*)p[7],damage=(double*)p[8]; auto matrix=(R*)p[9];
    auto offset=(V*)p[10];auto faces=(Quad*)p[11],out=(Quad*)p[12];
    auto counts=(int*)p[13];auto point=(F*)p[14],tint=(F*)p[15],bounds=(F*)p[16];
    auto height=(double*)p[17];
    auto dirty=(bool*)p[18];
    // Independent material domains. Each worker owns a disjoint slice.
    for(int i=first;i<end;i++){
        if(!dirty[i])continue;
        int at=i*n;
        auto g=w+i*7+3;double volume=(g[0]/.95+g[1]/.915+g[2]/1.005)*1.e-6;
        double k=290.+4100.*g[0]/max(1.e-8,g[0]+g[1]+g[2]);
        double norm=0.,base=.57+.25*(1.-exp(-spread[i]/.045));
        double *h=height+at;
        if(volume>0.)for(int j=0;j<n;j++){
            h[j]=pow(max(.01,base+relief[at+j]),1.45);
            norm+=h[j]*area[at+j];
        }
        double c=damage[i],scale=volume/max(1.e-20,norm);
        F lo={1,1,1},hi={-1,-1,-1};
        for(int j=0;j<n;j++){
            int ix=at+j;
            h[j]=volume>0.?h[j]*scale:0.;
            V v=matrix[i].forward(xyz[ix]+normal[ix]*h[j]);
            v.x*=1.+.19*c;v.y*=1.+.19*c;
            v.z=v.z*(1.-.57*c)+relief[ix]*c*.003;
            v=v+offset[i];
            V col=color[ix]*(j<edge?1.-.16*soft[i]:1.)+V{.065,.071,.037}*soft[i];
            if(volume>0.)col=col+(V{.986,.946,.779}-col)*(1.-exp(-h[j]*k));
            F f={float(v.x),float(v.y),float(v.z)};
            point[ix]=f;tint[ix]={float(col.x),float(col.y),float(col.z)};
            lo={min(lo.x,f.x),min(lo.y,f.y),min(lo.z,f.z)};
            hi={max(hi.x,f.x),max(hi.y,f.y),max(hi.z,f.z)};
        }
        bounds[2*i]=lo;bounds[2*i+1]=hi;
        int *count=counts+i*3;
        auto region=out+i*nfaces*2;
        count[0]=count[1]=count[2]=0;
        for(int j=0;j<nfaces;j++){
            Quad q=faces[i*nfaces+j];
            if((h[q.a]+h[q.b]+h[q.c]+h[q.d])*.25>.00028)
                region[nfaces+count[2]++]=q;
            else if(j<skinfaces)region[count[0]++]=q;
            else region[skinfaces+count[1]++]={q.a-edge,q.b-edge,q.c-edge,q.d-edge};
        }
    }
    // Reuse the actual seeded, oriented garnish geometry. Translate each flake
    // by its deformed anchor in the same local basis as the two tissue layers.
    auto anchors=(int*)p[19];auto flake=(V*)p[20];auto pigment=(F*)p[21];
    auto pieces=(int*)p[22];auto changed=(bool*)p[23];auto recolor=(bool*)p[24];
    auto garnish=(F*)p[25];auto hues=(F*)p[26];auto limits=(F*)p[27];
    constexpr int types=5, capacity=160, vertices=40;
    for(int i=first;i<end;i++){
        if(!changed[i])continue;
        F lo={1,1,1},hi={-1,-1,-1};
        int dest=i*types*capacity*vertices;
        for(int k=0;k<types;k++){
            const int base=(types*i+k)*capacity;
            const int count=pieces[types*i+k];
            if(recolor[i] && count)
                std::memcpy(hues+dest,pigment+base*vertices,count*vertices*sizeof(F));
            for(int a=base;a<base+count;a++){
                F pos=point[i*n+anchors[a]];
                for(int v=0;v<vertices;v++){
                    V d=flake[a*vertices+v];
                    d=matrix[i].forward(d);
                    F f={float(d.x+pos.x),float(d.y+pos.y),float(d.z+pos.z)};
                    garnish[dest++]=f;
                    lo={min(lo.x,f.x),min(lo.y,f.y),min(lo.z,f.z)};
                    hi={max(hi.x,f.x),max(hi.y,f.y),max(hi.z,f.z)};
                }
            }
        }
        limits[2*i]=lo;limits[2*i+1]=hi;
    }
}
