#include <immintrin.h>
// Identical double-precision operations to the two-volume semolina model.
// Accumulate per-node transfers in material order. Python retains the same
// pairwise reductions for the finite skillet, including masked totals.
#include "parallel.h"
using namespace strands;
extern "C" void heat_nodes(double dt,double mass,const double *bath,const V *x,
        double *u,double *skin,double *core,const double *film,unsigned char *wet,
        double *wet_time,double *work,int *count){
    auto [px,py,z,level,water,liquid,metal,covered]=*reinterpret_cast<const double (*)[8]>(bath);
    double *steam=work+2*N,*request=work+3*N;
    double change[]={-expm1(-dt/32.),-expm1(-dt/2.3),-expm1(-dt/(covered?10.:21.))};
    double conduct=-expm1(-dt/8.5);
    int immersed=0,wall=0;
    // Explicit four-lane doubles for the continuous fields. Gather
    // wet/wall energy in the same material order and use scalar expm1.
    using D=__m256d;
    auto C=[](double x){return _mm256_set1_pd(x);};
    auto load=[](const double *a){return _mm256_loadu_pd(a);};
    auto put=[](double *a,D v){_mm256_storeu_pd(a,v);};
    const double maxRequest=-expm1(-dt/198.);
    for(int i=0;i<N;i+=4){
        D target,rate;int kind[4];
        for(int j=0;j<4;j++){
            int k=i+j;
            double dx=x[k].x-px,dy=x[k].y-py,h=x[k].z;
            double rho=sqrt(dx*dx+dy*dy);
            bool w=rho<.13 && h<level && h>=z-.001 && water>1.;
            bool over=rho<.134 && h<z+.048 && h>=z-.001;
            bool onpan=over && h<z+.0025 && !w;
            bool vap=over && water>1. && liquid>76. && !w && !onpan;
            wet[k]=w;wet_time[k]+=w?dt:0.;
            kind[j]=w?1:vap?2:onpan?3:0;
            target[j]=w||vap?liquid:onpan?metal:21.;
            rate[j]=change[w||onpan?1:vap?2:0];
        }
        D U=load(u+i),S=load(skin+i),T=load(core+i);
        D cap=C(mass*1000)*(C(1.65)+C(4.18)*U+C(3.1)*load(film+i)/C(mass*1000));
        D energy=(target-S)*rate*cap*C(.42),wallCap=C(.42)*cap;
        S+=energy/wallCap;
        D loss=_mm256_min_pd(_mm256_max_pd(S-C(99.5),C(0.))*C(.42)*cap/C(2260.),U*C(mass)*C(1000.));
        put(steam+i,loss);
        S-=C(2260.)*loss/wallCap;
        U-=loss/C(1000*mass);
        D through=(S-T)*C(conduct);
        T+=through;S-=through*C(.58/.42);
        put(u+i,U);put(skin+i,S);put(core+i,T);
        for(int j=0;j<4;j++){
            bool waterSide=kind[j]==1||kind[j]==2;
            if(waterSide)work[immersed++]=energy[j];
            if(kind[j]==3)work[N+wall++]=energy[j];
            double a=unit((T[j]-48.)/49.);
            request[i+j]=waterSide?(1.68-U[j])*(a==1.?maxRequest:-expm1(-dt*a/198.))*(kind[j]==1?1.:.12):0.;
        }
    }
    count[0]=immersed;count[1]=wall;
}
extern "C" void absorb(double dt,double liquid,double share,double *core,double *u,
        const unsigned char *wet,double *work){
    auto uptake=work+3*N,volume=work+4*N,surface=work+5*N;
    for(int b=0;b<N;b+=K){
        for(int i=b;i<b+K;i++){
            double t=uptake[i]*=share;
            core[i]+=(liquid-core[i])*4.18*t/(1.65+4.18*(u[i]+t));
            u[i]+=t;
        }
        // Apply right flux first, then left, both from pre-flux values.
        double f[K-1];
        for(int i=0;i<K-1;i++)f[i]=(u[b+i+1]-u[b+i])*min(.20,dt*.008);
        for(int i=0;i<K-1;i++)u[b+i]+=f[i];
        for(int i=0;i<K-1;i++)u[b+i+1]-=f[i];
        for(int i=b;i<b+K;i++){
            volume[i]=wet[i]?.70+u[i]:0.;
            surface[i]=wet[i]?unit(u[i]/1.45):0.;
        }
    }
}
// Gravity on the plate side remains with advance() in the rod solver.
extern "C" int drift(double dt,const V*x,V*v,const unsigned char*wet,const V*sticks,
        const V*stickv,const double*drag,double plate,double level,int loose,int submerged){
    int contacts=0;
    for(int i=0;i<N;i++){
        if(!loose||x[i].x>=plate){
            v[i].z-=9.81*dt*(wet[i]?.32:1.);
            v[i]=v[i]*drag[wet[i]];
        }
        V d=x[i]-*sticks;
        double dist=d.length();
        if(submerged && wet[i] && sticks->z<level+.010)
            v[i]+=(*stickv-v[i])*(dt*(24*exp(-dist/.025)));
        if(dist<.009){
            contacts++;
            double a=max(0.,.006-dist)/max(dist,1.e-6);
            v[i]+=V{d.x*a*.22/dt,d.y*a*.22/dt,d.z*a*.22/dt};
        }
    }
    return contacts;
}

// Rigid food has one fixed pose for all thermal subcycles until the next
// PhysX fetch. Reuse only its distances, never its wetted area or heat flux.
extern "C" void panside(int n,const float*xyz,const double *pan,double*geometry,unsigned char*inside){
    const double a[]={0.,.112,.119,.125,.132,.138},b[]={0.,0.,.003,.011,.029,.045};
    for(int i=0;i<n;++i){
        double dx=xyz[3*i]-pan[0],dy=xyz[3*i+1]-pan[1],h=xyz[3*i+2],z=h-pan[2];
        double r=sqrt(dx*dx+dy*dy);
        int j=1;
        while(j<6 && a[j]<r)++j;
        double y=j==6?b[5]:r==a[j]?b[j]:b[j-1]+(b[j]-b[j-1])/(a[j]-a[j-1])*(r-a[j-1]);
        inside[i]=r<.139 && z>-.009 && z<.066;
        geometry[i]=h;geometry[n+i]=z-y;
    }
}
// NumPy still handles the six expm1 vectors and all sums (in material order).
extern "C" void skillet(int n,double dt,const double* p,const double* geometry,
    const unsigned char*inside,const double* params,double*shell,double*core,
    double*dried,const double*refill,double*micro,double*flux,double*arg){
    auto [level,water,bath_T,metal_T,covered,oil]=*reinterpret_cast<const double(*)[6]>(p);
    double steamRate=unit(water/20.)*unit((bath_T-62.)/35.);
    for(int i=0;i<n;i++){
        double g=params[i],thick=params[n+i],cap=params[2*n+i];
        double meat=params[3*n+i],fungus=params[4*n+i],veg=params[5*n+i];
        double here=inside[i],sub=unit((level-geometry[i]+thick)/(2*thick))*here;
        double bath=sub*min(1.,water/10.);
        double metal=unit(1.-(geometry[n+i]-thick)/.006)*here*(1.-.93*bath);
        double steam=steamRate*here,air=here?(covered?.00055:.004):.0055;
        double vapor=steam*(covered?.094:.031)*(1-bath);
        double cp=(g-dried[i]+refill[i])*3.38;
        double dry=(1.-bath)*(1.-.96*steam),contact=metal*dry;
        double hot_air=(1.-steam)*here*(1.-metal)*.011;
        double wall=(metal*.072+hot_air)*cp*.43,wet=(bath*.23+vapor)*cp*.43;
        double w=(metal_T-shell[i])*wall*dt,q=(bath_T-shell[i])*wet*dt;
        double tissue=(shell[i]-core[i])*cp*.57*.052*dt;
        core[i]+=tissue/(.57*cp);
        shell[i]+=(w+q-tissue)/(.43*cp)+dt*air*(21-shell[i]);
        double f=max(shell[i]-78.,0.)*(.0026+.012*contact)*dry*here*g*dt;
        double boil=max(shell[i]-99.,0.)*cp*.43;
        double leak=min(max(cap-dried[i],0.),(f+boil)/2260.);
        dried[i]+=leak;shell[i]-=2260*leak/(.43*cp);
        double crust=unit((dried[i]/g-.010)/.075);
        micro[i]=shell[i]+max(0.,metal_T-shell[i])*(.32+.49*crust)*sqrt(contact);
        flux[i]=sub*g;flux[n+i]=w;flux[2*n+i]=q;flux[3*n+i]=leak;flux[4*n+i]=cp;
        arg[i]=-dt*meat*contact*crust*min(2.,max(0.,(micro[i]-104)/36))/20;
        arg[n+i]=-dt*meat*unit((core[i]-54)/23)/8;
        arg[2*n+i]=-dt*unit((core[i]-44)/42)*fungus/34;
        arg[3*n+i]=-dt*unit((core[i]-55)/36)*veg/190;
        arg[4*n+i]=-dt*(metal+.5*bath)*min(1.,oil/4)/8;
        arg[5*n+i]=-dt*(bath+.18*steam);
    }
}

// Float64 pairwise summation in the same order as a contiguous NumPy
// reduction of this length. No fused contractions, no parallel reduction.
static double sum_rows(const double *x,int n){
    if(n<8){ double v=-0.;for(int i=0;i<n;i++)v+=x[i];return v; }
    if(n>128){
        int mid=(n/2)&~7;
        return sum_rows(x,mid)+sum_rows(x+mid,n-mid);
    }
    double s[8];
    for(int j=0;j<8;j++)s[j]=x[j];
    int i=8;
    for(;i+8<=n;i+=8)for(int j=0;j<8;j++)s[j]+=x[i+j];
    double total=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
    for(;i<n;i++)total+=x[i];
    return total;
}

// In one invocation, exchange heat, normalize requests against the finite
// pan, diffuse water along each beam and distribute all five films.
// state: steam loss, water gain, displaced volume, bath J, metal J, wet sum.
// ledger: water issued/evaporated/absorbed/mushroom, 5 doses, 5 bound.
extern "C" void beam_heat(double dt,double mass,const double *bath,const V *x,
        double *u,double *skin,double *core,unsigned char *wet,double *wet_time,
        double *work,int *count,double *ledger,double *state,
        double *oil,double *ketchup,double *consomme,double *salt,double *pepper){
    alignas(64) double film[N];
    for(int i=0;i<N;i++)film[i]=oil[i]+ketchup[i]+consomme[i]+salt[i]+pepper[i];
    heat_nodes(dt,mass,bath,x,u,skin,core,film,wet,wet_time,work,count);
    state[3]=sum_rows(work,count[0]);state[4]=sum_rows(work+N,count[1]);
    state[0]=sum_rows(work+N*2,N);
    double *request=work+N*3;
    double want=sum_rows(request,N)*mass*1000;
    ledger[1]+=state[0];ledger[2]-=state[0];
    auto water=[&]{return max(0.,ledger[0]-ledger[1]-ledger[2]-ledger[3]);};
    absorb(dt,bath[5],min(1.,water()/max(1.e-12,want)),core,u,wet,work);
    state[1]=sum_rows(request,N)*mass*1000;
    ledger[2]+=state[1];
    double freeFilms=ledger[14];
    double remaining=water()+freeFilms;
    state[2]=sum_rows(work+N*4,N)*mass*1000*min(1.,remaining/115.);
    double *surface=work+N*5;
    state[5]=sum_rows(surface,N);
}
extern "C" void surface_gain(double mass,double gain,double wetted,const double *surface,double *ledger,
                           double *sauce,double *oil,double *ketchup,double *consomme,double *salt,double *pepper){
        double *films[]={oil,ketchup,consomme,salt,pepper};
        for(int j=0;j<5;j++){
            double amount=max(0.,ledger[4+j]-ledger[9+j])*gain;
            const double q=amount/wetted;
            for(int i=0;i<N;i++)films[j][i]+=surface[i]*q;
            ledger[9+j]+=amount;
        }
        for(int i=0;i<N;i++)sauce[i]=unit(ketchup[i]/(mass*1000*.48));
}

// Pack the real force tensor once per material interval. Preserve NumPy's
// row-major work reduction and float32 mask, including pure moments.
// Velocities and angular velocities are adjacent triples in a fetched row.
extern "C" int pack_loads(int n,int base,const double* f,const double* tau,
                         const float* vel,const float* pos,float* forces,
                         float* torques,float* points,unsigned* ids,double* work){
    alignas(64) double power[3*317];
    int k=0;
    for(int i=0;i<n;i++){
        unsigned j=base+i;
        bool any=false;
        for(int c=0;c<3;c++){
            int a=3*i+c,b=3*j+c;
            forces[b]=float(f[a]);torques[b]=float(tau[a]);points[b]=pos[a];
            any|=forces[b]!=0.f || torques[b]!=0.f;
            power[a]=f[a]*vel[6*i+c]+tau[a]*vel[6*i+c+3];
        }
        ids[k]=j;
        k+=any;
    }
    *work=sum_rows(power,3*n);
    return k;
}

// Compare the completed off-pan inputs before permitting a result commit.
// No transfer or solver reads the live arrays. Reassemble exact wet masses
// at the validation point without allocating a second set of five films.
#include <cstring>
extern "C" int same_plate(const Data *d,const V*x,const V*v,const double*u,double mass,
                         const double*a,const double*b,const double*c,const double*e,const double*f,
                         const Patch *patch,int n){
    if(n!=d->count || memcmp(x,d->x,sizeof(d->x)) || memcmp(v,d->v,sizeof(d->v)) ||
       memcmp(u,d->u,sizeof(d->u)) || (n&&memcmp(patch,d->patches,n*sizeof(Patch))))return 0;
    alignas(32) double current[N];
    for(int i=0;i<N;i++)
        current[i]=mass*(1.+u[i])+(a[i]+b[i]+c[i]+e[i]+f[i])*.001;
    return !memcmp(current,d->mass,sizeof(current));
}

// Temperature-dependent drift is split at the fixture impulse. Keep the
// actual vector transcendental functions in NumPy, including wet drag.
extern "C" void gravity(double dt,const V*x,V*v,const unsigned char*wet,const double*drag,
                         double edge,int loose){
    for(int i=0;i<N;i++){
        if(loose && x[i].x<edge)continue;
        v[i].z-=9.81*dt*(wet[i]?.32:1.);
        v[i]=v[i]*drag[wet[i]];
    }
}
extern "C" int stick_distance(const V*x,const V*tool,double *dist){
    int n=0;
    for(int i=0;i<N;i++){
        dist[i]=(x[i]-*tool).length();n+=dist[i]<.009;
    }
    return n;
}
extern "C" void stir_drag(double dt,const V*x,V*v,const V*tool,const V*speed,
                           const double*dist,const double*coupling,int near){
    for(int i=0;i<N;i++){
        if(coupling)v[i]+=(*speed-v[i])*(dt*(24*coupling[i]));
        if(near){
            V d=x[i]-*tool;
            double a=max(0.,.006-dist[i])/max(dist[i],1.e-6);
            v[i]+=V{d.x*a*.22/dt,d.y*a*.22/dt,d.z*a*.22/dt};
        }
    }
}

// Specialized off-pan conduction. Same binary64 order as heat_nodes and
// absorb, with no possible liquid request, wall contact or film transfer.
// Return the total flash evaporation to the live pan ledger.
extern "C" double air_cooling(double dt,double mass,double *u,double *skin,double *core,
    unsigned char *wet,double *loss,const double *a,const double *b,const double *c,
    const double *d,const double *e){
    const double through=-expm1(-dt/8.5),air=-expm1(-dt/32.);
    for(int i=0;i<N;i++){
        double film=a[i]+b[i]+c[i]+d[i]+e[i];
        double cap=(mass*1000)*(1.65+4.18*u[i]+3.1*film/(mass*1000));
        double s=skin[i],t=core[i];
        s+=(21.-s)*air*cap*.42/(.42*cap);
        double steam=min(max(s-99.5,0.)*.42*cap/2260.,u[i]*mass*1000.);
        loss[i]=steam;
        s-=2260.*steam/(.42*cap);
        u[i]-=steam/(1000*mass);
        double q=(s-t)*through;
        core[i]=t+q;skin[i]=s-q*(.58/.42);
        wet[i]=0;
    }
    const double scale=min(.20,dt*.008);
    for(int b=0;b<N;b+=K){
        double flux[K-1];
        for(int i=0;i<K-1;i++)flux[i]=(u[b+i+1]-u[b+i])*scale;
        for(int i=0;i<K-1;i++)u[b+i]+=flux[i];
        for(int i=0;i<K-1;i++)u[b+i+1]-=flux[i];
    }
    return sum_rows(loss,N);
}

// One call for a fixed, freshly fetched food pose. The last beam exchange
// stays in Strands.step, AFTER the parcel reaction, exactly as before.
extern "C" void thermal_interval(int n,int steps,double dt,double mass,
    const float *xyz,unsigned char *inside, const double *pan, double *h,
    double *ledger,double **a, int *counts, unsigned char *wet,V *x){
    auto [geo,params,shell,core,dried,refill,micro,flux,arg,brown,set,soft,veg,
          glaze,deficit,collapse,u,skin,inner,wetTime,work,sauce,oil,ketchup,
          stock,salt,pepper]=*reinterpret_cast<double*(*)[27]>(a);
    auto &[metal,bath,boiling,total,last,clock,disp,volume,jwet,jwall,heat,
           lidT,power,lid,sizzle,vapor,area]=*reinterpret_cast<double(*)[17]>(h);
    double *fields[]={brown,set,soft,veg,glaze};
    auto water=[&]{return max(0.,ledger[0]-ledger[1]-ledger[2]-ledger[3]);};
    auto free=[&]{
        double extra=0;
        for(int i=0;i<5;i++)extra+=max(0.,ledger[4+i]-ledger[9+i]);
        ledger[14]=extra;
        return water()+extra;
    };
    auto level=[&]{return pan[2]+(free()+disp+volume)*1e-6/area;};
    panside(n,xyz,pan,geo,inside);
    for(int step=0;step<steps;step++){
        double env[]={level(),water(),bath,metal,lid,ledger[4]};
        skillet(n,dt,env,geo,inside,params,shell,core,dried,refill,micro,flux,arg);
        disp=sum_rows(flux,n)*min(1.,free()/45.);
        for(int j=0;j<5;j++){
            auto field=fields[j],rate=arg+j*n;
            for(int i=0;i<n;i++)field[i]+=(1.-field[i])*(-expm1(rate[i]));
        }
        double *demand=arg+5*n,*cp=flux+4*n;
        for(int i=0;i<n;i++)
            demand[i]=max(dried[i]*.91-refill[i],0.)*(-expm1(demand[i]*soft[i]/46.));
        double share=min(1.,water()/max(sum_rows(demand,n),1.e-10));
        for(int i=0;i<n;i++){
            double d=demand[i]*=share;
            shell[i]+=(bath-shell[i])*d*4.18/(.43*cp[i]+d*4.18);
            refill[i]+=d;
            deficit[i]=(dried[i]-refill[i])/params[i];
            collapse[i]=.105*soft[i]+.62*deficit[i];
        }
        ledger[3]+=sum_rows(demand,n);
        double leak=sum_rows(flux+3*n,n);
        sizzle=leak/dt;
        double wall=sum_rows(flux+n,n)+jwall, liquid=sum_rows(flux+2*n,n)+jwet;
        heat+=jwet+jwall;jwet=jwall=0.;clock+=dt;
        double f=free(),cap=max(1.,f*3.9);
        double exchange=f>.01?(metal-bath)*min(80.,cap/1.5)*dt:0.;
        metal+=(dt*(power-(metal-21)*4.2)-exchange-wall)/410.;
        bath+=(exchange-liquid-dt*(bath-21)*(lid?.45:1.8))/cap;
        last=min(water(),max(0.,(bath-99.5)*cap)/2260.);
        bath-=last*2260./cap;
        total+=last;boiling+=(last/dt-boiling)*min(1.,dt/.8);
        ledger[1]+=last*(lid?.105:1.);
        if(free()<.01)bath=21.;
        vapor+=last+leak;
        lidT+=dt*(lid?(bath-lidT)*.085:(21.-lidT)*.008);
        if(step+1==steps)break;
        double boundary[]={pan[0],pan[1],pan[2],level(),water(),bath,metal,lid},state[6];
        beam_heat(dt,mass,boundary,x,u,skin,inner,wet,wetTime,work,counts,
                  ledger,state,oil,ketchup,stock,salt,pepper);
        jwet+=state[3];jwall+=state[4];volume=state[2];
        if(state[5]>0.){
            double c=std::clamp(180./max(free(),1.),.20,1.);
            double gain=-expm1(-dt*c/110.)*state[5]/N;
            surface_gain(mass,gain,state[5],work+5*N,ledger,sauce,oil,ketchup,stock,salt,pepper);
        }
    }
}

#include "feedback.h"
