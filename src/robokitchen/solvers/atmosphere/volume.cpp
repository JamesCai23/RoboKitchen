// Scene-coupled air and aerosol transport.
// Solid/food energy resides in the caller. Ports are tagged per exposed face.
// Finite-volume indoor thermo-hygrometric prototype. SI, T stored as degrees C.
// Staggered positive-face velocities, cell-centred pressure and scalar anomalies.
// Climate / food quality benchmark only. No GPU runtime dependencies.
#include <cmath>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <array>
#include <string>
#include <cstring>
using std::vector;
namespace {
constexpr double P=101325., rho=1.18, cp=1006., lv=2.45e6, eps=.621945;
constexpr double ref=22., kappa=.0035, nu=.004;
double psat(double C){ // ASHRAE saturation over liquid water
    double t=C+273.15;
    return std::exp(-5800.2206/t+1.3914993+t*(-.048640239+t*(.000041764768-.000000014452093*t))+6.5459673*std::log(t));
}
double ratio(double p){return eps*p/(P-p);}
double pv(double w){return P*w/(eps+w);}
struct Wall{int i;bool glass;double temp,water;};
struct Port{int i,axis,sign;};
struct Air{
    int n[3],s[3],size,nit,steps=0;
    double dx,area,dm,dt_max,w0,vol,invIn,invOut;
    vector<int> cells,mask;
    vector<Port> inlet,exit;

    // Optional dilute aerosol, stored as kg per cell, transported at each air substep.
    // No source term for gas flames: cooking aerosol is distinct from combustion vapor.
    vector<double> aerosol, ds, aerosol_source;
    double smokeIn=0,smokeOut=0;
    vector<Wall> walls;
    vector<double> u[3],f[3],t,w,l,dtc,dw,dl,p,rhs;
    struct Stencil{int i,a,b,c,d,e,g;double inv;};
    vector<Stencil> S[2];
    double tm=0,msLoss=0,ea=0,ventH=0,ventM=0,bath=0,condGross=0;
    double peakDiv=0,peakCfl=0,lastDiv=0,maxSpeed=0,lastRate=0,lastQ=0,lastPower=0;
    double glass0=13,bathT=10;

    double sat[2001],previousQ=0; int transient=0;
    Air(double d,double rh,double win,int sweeps,double maxdt,const int* shape,const unsigned char* blocked,const unsigned char* tags)
        :nit(sweeps),dx(d),area(d*d),dm(rho*d*d*d),dt_max(maxdt),w0(ratio(psat(ref)*rh)),bathT(win){
        std::copy(shape,shape+3,n);
        s[0]=1;s[1]=n[0]+2;s[2]=s[1]*(n[1]+2);size=s[2]*(n[2]+2);
        for(int j=0;j<=2000;j++)sat[j]=psat(j*.05);
        mask.resize(size);for(auto a:{&p,&rhs,&t,&w,&l,&dtc,&dw,&dl})a->resize(size);
        for(int a=0;a<3;a++){u[a].resize(size);f[a].resize(size);}
        // C order input [z,y,x], six face labels per cell (-X,+X,-Y,+Y,-Z,+Z).
        int index=0;
        for(int z=1;z<=n[2];z++)for(int y=1;y<=n[1];y++)for(int x=1;x<=n[0];x++,index++){
            if(blocked[index])continue;
            int i=x+y*s[1]+z*s[2];
            mask[i]=1;cells.push_back(i);
        }
        if(cells.empty())throw std::invalid_argument("Empty domain");
        vol=cells.size()*dx*area;
        glass0=(10*bathT+3.5*ref)/13.5;
        for(int i:cells){
            int z=i/s[2],y=(i%s[2])/s[1],x=i%s[1];
            int raw=(x-1)+n[0]*((y-1)+n[1]*(z-1));
            int nb[6],num=0;
            for(int k=0;k<6;k++){
                int j=i+(k%2?1:-1)*s[k/2];nb[k]=mask[j]?j:0;
                int tag=tags[6*raw+k];
                if(mask[j]){
                    if(tag)throw std::invalid_argument("Boundary not adjacent to solid");
                    num++;continue;
                }
                if(tag==1||tag==2){
                    (tag==1?inlet:exit).push_back({i,k/2,k%2?1:-1});continue;
                }
                bool win=tag==3;
                walls.push_back({i,win,win?glass0:ref,0.});
            }
            if(!num)throw std::invalid_argument("Isolated cell");
            S[(x+y+z)&1].push_back({i,nb[0],nb[1],nb[2],nb[3],nb[4],nb[5],1./num});
        }
        if(inlet.empty()!=exit.empty())throw std::invalid_argument("Unbalanced ventilation");
        invIn=inlet.empty()?0.:1./(area*inlet.size());
        invOut=exit.empty()?0.:1./(area*exit.size());
    }
    double saturation(double C)const{
        if(C<0 || C>=100)return psat(C);
        double a=C*20;int i=int(a);return sat[i]+(a-i)*(sat[i+1]-sat[i]);
    }
    void vents(double q){
        for(auto a:inlet)u[a.axis][a.i-(a.sign<0?s[a.axis]:0)]=-a.sign*q*invIn;
        for(auto a:exit)u[a.axis][a.i-(a.sign<0?s[a.axis]:0)]=a.sign*q*invOut;
    }
    double div(int i)const{
        return (u[0][i]-u[0][i-1])+(u[1][i]-u[1][i-s[1]])+(u[2][i]-u[2][i-s[2]]);
    }
    void velocity(double dt,double q){
        vents(q);
        // Explicit upwind MAC predictor. The pressure correction uses a Neumann
        // system on all fluid neighbours and fixed, exactly balanced port fluxes.
        for(int k=0;k<3;k++){
            const double *a=u[k].data();int sk=s[k];
            for(int i:cells){
                int j=i+sk;if(!mask[j])continue;
                double v=a[i],du=0;
                for(int m=0;m<3;m++){
                    int r=s[m];double adv=.25*(u[m][i]+u[m][i-r]+u[m][j]+u[m][j-r]);
                    du+=nu/dx*(a[i+r]+a[i-r]-2*v)-adv*(adv>0?v-a[i-r]:a[i+r]-v);
                }
                double b=0;
                if(k==2)b=4.905*((t[i]+t[j])/(ref+273.15)+.608*(w[i]+w[j])-l[i]-l[j]);
                f[k][i]=v+dt*(du/dx+b);
            }
        }
        for(int k=0;k<3;k++)std::swap(u[k],f[k]);
        vents(q);
        for(int i:cells)rhs[i]=-div(i)*dx/dt;
        const double omega=std::min(1.88,2./(1.+std::sin(3.14159265/n[0])));
        double* a=p.data();
        if(q!=previousQ){transient=2;previousQ=q;}
        const int iterations=nit+(transient?16*std::max({n[0],n[1],n[2]}):0);
        if(transient) --transient;
        for(int sweep=0;sweep<iterations;sweep++)for(const auto& col:S)for(const auto& z:col){
            double sum=a[z.a]+a[z.b]+a[z.c]+a[z.d]+a[z.e]+a[z.g];
            a[z.i]+=omega*((rhs[z.i]+sum)*z.inv-a[z.i]);
        }
        double offset=a[cells[0]];
        for(int i:cells)a[i]-=offset;
        for(int k=0;k<3;k++){
            int sk=s[k];for(int i:cells)if(mask[i+sk])u[k][i]-=dt/dx*(a[i+sk]-a[i]);
        }
        lastDiv=0;maxSpeed=0;
        for(int i:cells){
            lastDiv=std::max(lastDiv,std::abs(div(i))/dx);
            double out=0;
            for(int k=0;k<3;k++)out+=std::max(0.,u[k][i])+std::max(0.,-u[k][i-s[k]]);
            maxSpeed=std::max(maxSpeed,out);
        }
        peakDiv=std::max(peakDiv,lastDiv);
    }
    void set_smoke(const double* rows,int count){
        if(aerosol.empty()){
            aerosol.resize(size);ds.resize(size);aerosol_source.resize(size);
        }
        std::fill(aerosol_source.begin(),aerosol_source.end(),0.);
        for(int j=0;j<count;++j){
            const double* a=rows+4*j;
            for(int k=0;k<3;k++)if(!(a[k]>=0 && a[k]<n[k]))throw std::runtime_error("Bad smoke index");
            int i=1+int(a[0])+(int(a[1])+1)*s[1]+(int(a[2])+1)*s[2];
            if(!mask[i]||!std::isfinite(a[3])||a[3]<0)throw std::runtime_error("Invalid aerosol source");
            aerosol_source[i]+=a[3];
        }
    }
    template<bool Smoke> void transport(double dt,double q){
        double r=dt/dx,df=kappa*dt/area;
        for(int i:cells)dtc[i]=dw[i]=dl[i]=0;
        if constexpr(Smoke)for(int i:cells)ds[i]=0;
        // Anomaly variables give exact cancellation of the reference-state
        // inflow and outflow and avoid artificial heating by projection residuals.
        for(int k=0;k<3;k++){
            int sk=s[k];
            for(int i:cells){
                int j=i+sk;if(!mask[j])continue;
                double v=r*u[k][i],ca=df+std::max(v,0.),cb=df-std::min(v,0.);
                double ft=ca*t[i]-cb*t[j],fw=ca*w[i]-cb*w[j],fl=ca*l[i]-cb*l[j];
                if constexpr(Smoke){
                    double m=ca*aerosol[i]-cb*aerosol[j];
                    ds[i]-=m;ds[j]+=m;
                }
                dtc[i]-=ft;dtc[j]+=ft;dw[i]-=fw;dw[j]+=fw;dl[i]-=fl;dl[j]+=fl;
            }
        }
        for(auto port:exit){
            int i=port.i;
            double v=q/exit.size()*dt*rho/dm;
            dtc[i]-=v*t[i];dw[i]-=v*w[i];dl[i]-=v*l[i];
            if constexpr(Smoke){
                double m=v*aerosol[i];ds[i]-=m;smokeOut+=m;
            }
            ventM+=dm*v*(w[i]+l[i]);ventH+=dm*v*(cp*t[i]+lv*w[i]);
        }
        if constexpr(Smoke)for(int i:cells){
            double input=dt*aerosol_source[i];smokeIn+=input;
            aerosol[i]+=ds[i]+input;
            if(!std::isfinite(aerosol[i])||aerosol[i]<-1e-17)throw std::runtime_error("Invalid smoke density");
        }
        for(int i:cells){t[i]+=dtc[i];w[i]+=dw[i];l[i]+=dl[i];}
    }
    void surface(double dt){
        for(auto& face:walls){
            int i=face.i;
            double dE=3.5*area*dt*(face.temp-ref-t[i]);
            double external=area*dt*(face.glass?10.:1.5)*((face.glass?bathT:ref)-face.temp);
            double mass=0;
            {
                double ws=ratio(saturation(face.temp));
                mass=.003*area*rho*dt*(w[i]+w0-ws);
                mass=std::max(-face.water,mass);
                face.water+=mass;w[i]-=mass/dm;
                condGross+=std::max(0.,mass);
            }
            t[i]+=dE/(dm*cp);
            face.temp+=(-dE+external+lv*mass)/(area*(face.glass?8500.:15000.));
            bath+=external;
        }
    }
    // A source row supplies interior voxel coordinates, sensible W and vapor kg/s.
    // Vapor enters with the same enthalpy reference as in the appliance balance.
    void inject(double dt,const double* rows,int count){
        for(int j=0;j<count;j++){
            const double* a=rows+5*j;
            int i=1+int(a[0])+(int(a[1])+1)*s[1]+(int(a[2])+1)*s[2];
            t[i]+=a[3]*dt/(dm*cp);
            w[i]+=a[4]*dt/dm;
            ea+=(a[3]+a[4]*lv)*dt;
            msLoss+=a[4]*dt;
        }
    }
    void phase(){
        for(int i:cells){
            if(t[i]<-ref||t[i]>70||!std::isfinite(t[i]+w[i]+l[i])||w[i]+w0<0||l[i]<-1e-11)
                throw std::runtime_error("State outside supported air range");

            double ws=ratio(saturation(t[i]+ref));
            if(w[i]+w0<=ws && l[i]<=0)continue;
            // Reversible saturation adjustment. Suspended condensate moves
            // with the air, without settling, and carries zero reference enthalpy.
            double total=w[i]+l[i],energy=t[i]+w[i]*(lv/cp);
            double low=energy-total*(lv/cp),high=std::max(70.,t[i]);
            if(low+ref>=0&&low+ref<100&&w0+total<=ratio(saturation(low+ref))){
                t[i]=low;w[i]=total;l[i]=0;continue;
            }
            low=std::max(low,-ref);
            for(int j=0;j<38;j++){
                double mid=(low+high)*.5;
                if(mid+lv/cp*(ratio(saturation(mid+ref))-w0)>energy)high=mid;else low=mid;
            }
            t[i]=.5*(low+high);w[i]=(energy-t[i])*cp/lv;l[i]=total-w[i];
        }
    }
    void advance(double amount,double q,const double* rows,int count){
        if(!(amount>0&&amount<=.1&&q>=0&&q<=.23)|| (q>0&&exit.empty()))throw std::runtime_error("Invalid controls");
        lastPower=lastRate=0;
        for(int j=0;j<count;j++){
            const double* a=rows+5*j;
            for(int k=0;k<3;k++)if(!(a[k]>=0 && a[k]<n[k]))throw std::runtime_error("Bad source index");
            int i=1+int(a[0])+(int(a[1])+1)*s[1]+(int(a[2])+1)*s[2];
            if(!mask[i]||!std::isfinite(a[3]+a[4])||a[4]<0)throw std::runtime_error("Invalid source");
            lastPower+=a[3];lastRate+=a[4];
        }
        double left=amount;lastQ=q;
        while(left>1e-9){
            double dt=std::min({left,dt_max,.55/(std::max(maxSpeed,q*invOut)/dx+6*std::max(nu,kappa)/area)});
            // Avoid a tiny remainder step destabilizing the warm-started pressure correction.
            if(dt<left)dt=left/std::ceil(left/dt);
            if(dt<1e-8)throw std::runtime_error("Unstable time step");
            velocity(dt,q);
            double cfl=dt*(maxSpeed/dx+6*kappa/area);
            peakCfl=std::max(peakCfl,cfl);
            if(cfl>.98)throw std::runtime_error("CFL exceeded");
            if(aerosol.empty())transport<false>(dt,q);else transport<true>(dt,q);
            surface(dt);inject(dt,rows,count);phase();
            left-=dt;tm+=dt;steps++;
        }
    }
    void observe(double *o){
        double T=0,W=0,L=0,H=0,maxT=-1e3,mxH=0,Ewall=0,mwall=0,mglass=0,gT=0,ng=0;
        for(int i:cells){
            T+=t[i];W+=w[i];L+=l[i];
            double r=pv(w0+w[i])/saturation(ref+t[i]);
            H+=r;maxT=std::max(maxT,t[i]);mxH=std::max(mxH,r);
        }
        for(auto a:walls){
            Ewall+=area*(a.glass?8500.:15000.)*(a.temp-(a.glass?glass0:ref));
            mwall+=a.water;
            if(a.glass){mglass+=a.water;ng++;gT+=a.temp;}
        }
        double massErr=-msLoss+dm*(W+L)+mwall+ventM;
        double eair=dm*(cp*T+lv*W);
        double heatErr=eair+Ewall+ventH-bath-ea;
        double num=cells.size();
        double vals[]={tm,lastRate*1000,ref+T/num,100*H/num,(w0+W/num)*1000,ref+maxT,100*mxH,
                       ng?gT/ng:0.,mglass*1000,mwall*1000,condGross*1000,L*dm*1000,W*dm*1000,ventM*1000,msLoss*1000,
                       massErr*1000,ea/1000,ventH/1000,bath/1000,Ewall/1000,eair/1000,heatErr,lastDiv,peakDiv,peakCfl,vol,num,
                       double(steps),lastPower,lastQ*3600.,maxSpeed};
        std::copy(std::begin(vals),std::end(vals),o);
    }
    void point(int i,float *v)const{
        if(!mask[i]){for(int m=0;m<7;m++)v[m]=NAN;return;}
        v[0]=ref+t[i];v[1]=100*pv(w[i]+w0)/saturation(ref+t[i]);v[2]=1000*(w[i]+w0);
        for(int k=0;k<3;k++)v[3+k]=.5*(u[k][i]+u[k][i-s[k]]);
        v[6]=1000*l[i];
    }
};
thread_local std::string error;
}
extern "C" {
const char* air_error(){return error.c_str();}
void* air_new(double dx,double rh,double win,int sweeps,double maxdt,const int* dims,const unsigned char* blocked,const unsigned char* tags){
    try{return new Air(dx,rh,win,sweeps,maxdt,dims,blocked,tags);}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
void air_free(Air*a){delete a;}
int air_step(Air*a,double dt,double flow,const double* rows,int count){
    try{a->advance(dt,flow,rows,count);return 0;}catch(const std::exception& e){error=e.what();return 1;}
}
int air_smoke(Air*a,const double* rows,int count){
    try{a->set_smoke(rows,count);return 0;}catch(const std::exception& e){error=e.what();return 1;}
}
void air_aerosol(Air*a,double*out,float* field){
    double mass=0;
    if(!a->aerosol.empty())for(int i:a->cells)mass+=a->aerosol[i];
    out[0]=a->smokeIn;out[1]=a->smokeOut;out[2]=mass;
    if(!field)return;
    for(int z=1;z<=a->n[2];z++)for(int y=1;y<=a->n[1];y++)for(int x=1;x<=a->n[0];x++){
        int i=x+y*a->s[1]+z*a->s[2];
        *field++=a->aerosol.empty()?0.f:float(a->aerosol[i]*1.e6/(a->dx*a->area));
    }
}
void air_state(Air*a,double*o){a->observe(o);}
void air_read(Air*a,float*v){
    for(int z=1;z<=a->n[2];z++)for(int y=1;y<=a->n[1];y++)for(int x=1;x<=a->n[0];x++){
        a->point(x+y*a->s[1]+z*a->s[2],v);v+=7;
    }
}
void air_probe(Air*a,int x,int y,int z,float*v){a->point(x+1+(y+1)*a->s[1]+(z+1)*a->s[2],v);}
}
