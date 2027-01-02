// Preserve the 04E backward-Euler bridge system, including every lip sample.
// Use each body's incident links to assemble J Minv J^T without storing zero blocks.
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace Eigen;
using V=Vector3d;
using Q=Quaterniond;
using M=Matrix3d;
using A=Matrix<double,6,6>;
using X=Matrix<double,6,1>;
using I=std::int64_t;
constexpr double H=1./240;
constexpr int NB=21, NL=24;
extern "C" void dgesv_(int*,int*,double*,int*,int*,double*,int*,int*);

static M skew(const V& r) {
    M m;
    m << 0,-r.z(),r.y(), r.z(),0,-r.x(), -r.y(),r.x(),0;
    return m;
}
static V rv(Q r) {
    r.normalize();
    if(r.w()<0.)r.coeffs()*=-1;
    double a=2*std::atan2(r.vec().norm(),r.w());
    return (a<1.e-3?2.+a*a/12.+7.*a*a*a*a/2880.:a/std::sin(.5*a))*r.vec();
}
static V limit(const V& x, double cap){
    return std::min(1.,cap/std::max(x.norm(),1.e-12))*x;
}
extern "C" void drive(void** p) {
    auto pos=(V*)p[0], v=(V*)p[1], w=(V*)p[2], target=(V*)p[3];
    auto pitch=(double*)p[4], mass=(double*)p[5];
    auto inertia=(V*)p[6]; auto enabled=(bool*)p[7];
    auto rot=(double*)p[8];auto com=(V*)p[9];
    auto F=(V*)p[10],T=(V*)p[11];
    for(int i=0;i<NB;++i){
        if(!enabled[i]){ F[i].setZero(); T[i].setZero(); continue; }
        Q current=Map<const Q>(rot+4*i);
        Q aim(AngleAxisd(pitch[i],V::UnitY()));
        V err=target[i]-pos[i];
        if(i==20)err+=aim*(*com);
        double cap=i==20?14.:(i>=18?.045:5.);
        F[i]=limit(mass[i]*(2900*err-91*v[i]+V(0.,0.,9.81)),cap);
        V turn=2500*rv(aim*current.conjugate())-90*w[i];
        T[i]=limit(current*(inertia[i].cwiseProduct(current.conjugate()*turn)),.18);
    }
}
struct Edge { int row; A J; };
struct Incidence { int count=0; Edge e[6]; };
extern "C" int bridges(void** p) {
    auto pos=(V*)p[0],v=(V*)p[1],w=(V*)p[2];
    auto quat=(double*)p[3];auto mass=(double*)p[4];auto inertia=(V*)p[5];
    auto a=(I*)p[6],b=(I*)p[7];auto left=(V*)p[8],right=(V*)p[9],off=(V*)p[10];
    auto lips=(V*)p[11];auto wall=(I*)p[12];
    auto active=(bool*)p[13];auto fail=(double*)p[14];
    auto K=(double*)p[15],C=(double*)p[16],cond=(double*)p[17];
    auto F=(V*)p[18],T=(V*)p[19];
    auto temp=(double*)p[20],gap=(double*)p[21],peak_gap=(double*)p[22];
    auto lip_gap=(double*)p[23],tick_gap=(double*)p[24],max_gap=(double*)p[25];
    auto force=(double*)p[26],tears=(double*)p[27];
    V ra[NL],rb[NL],delta[NL];
    M R[NB]; Q q[NB];
    for(int i=0;i<NB;++i){q[i]=Map<const Q>(quat+4*i);R[i]=q[i].toRotationMatrix();}
    for(int l=0;l<16;++l){
        const int j=wall[l],u=a[j],d=b[j];
        double longest=0.;
        for(int t=0;t<146;++t){
            V x=lips[l*146+t];
            V lpos=R[u]*(x-off[u])+pos[u],rpos=R[d]*(x-off[d])+pos[d];
            longest=std::max(longest,(rpos-lpos).squaredNorm());
        }
        lip_gap[l]=std::sqrt(longest);
        if(active[j])tick_gap[l]=std::max(tick_gap[l],lip_gap[l]);
        max_gap[l]=std::max(max_gap[l],tick_gap[l]);
    }
    int live[NL],count=0,ntear=0;
    for(int j=0;j<NL;++j){
        int u=a[j],d=b[j];
        ra[j]=R[u]*left[j];rb[j]=R[d]*right[j];
        delta[j]=(pos[d]+rb[j])-(pos[u]+ra[j]);
        gap[j]=delta[j].norm();
        if(active[j]){
            peak_gap[j]=std::max(peak_gap[j],gap[j]);
            V dv=v[d]+w[d].cross(rb[j])-v[u]-w[u].cross(ra[j]);
            double opening=dv.dot(delta[j])/std::max(1.e-12,gap[j]);
            double e=.5*K[6*j]*gap[j]*gap[j];
            if(e>=.5*K[6*j]*fail[j]*fail[j] && opening>0.){
                active[j]=false;
                auto item=tears+7*(ntear++);
                item[0]=j;item[1]=force[j];item[2]=e;item[3]=opening;
                Map<V>(item+4)=pos[d]+rb[j];
            } else live[count++]=j;
        }
        force[j]=0.;
    }
    if(!count)return ntear;
    Incidence links[NB];
    int n=count*6;
    MatrixXd lhs=MatrixXd::Zero(n,n);
    VectorXd rhs(n);
    for(int k=0;k<count;++k){
        int j=live[k],u=a[j],d=b[j];
        X strain; strain<<delta[j],rv(q[d]*q[u].conjugate());
        for(int i=0;i<6;++i){
            double stiffness=K[6*j+i], visc=C[6*j+i]+H*stiffness;
            rhs[6*k+i]=stiffness/visc*strain[i];
            lhs(6*k+i,6*k+i)=1./visc;
        }
        for(int z=0;z<2;++z){
            Incidence& set=links[z?d:u];
            if(set.count>=6)return -2;
            Edge& link=set.e[set.count++];
            link.row=6*k;
            link.J=(z?1.:-1.)*A::Identity();
            if(z)link.J.topRightCorner<3,3>()=-skew(rb[j]-.5*delta[j]);
            else link.J.topRightCorner<3,3>()=skew(ra[j]+.5*delta[j]);
        }
    }
    for(int i=0;i<NB;++i){
        Incidence& set=links[i];
        if(!set.count)continue;
        A inv=A::Zero();
        inv.topLeftCorner<3,3>()=M::Identity()/mass[i];
        inv.bottomRightCorner<3,3>()=R[i]*inertia[i].cwiseInverse().asDiagonal()*R[i].transpose();
        X free,ft;free<<v[i],w[i];ft<<F[i],T[i];free+=H*(inv*ft);
        for(int k=0;k<set.count;++k){
            auto& x=set.e[k];
            rhs.segment<6>(x.row).noalias()+=x.J*free;
            const A half=x.J*inv;
            for(int l=0;l<set.count;++l){
                auto& y=set.e[l];
                lhs.block<6,6>(x.row,y.row).noalias()+=H*(half*y.J.transpose());
            }
        }
    }
    int piv[6*NL],nrhs=1,info=0;
    dgesv_(&n,&nrhs,lhs.data(),&n,piv,rhs.data(),&n,&info);
    if(info || !rhs.allFinite())return -1;
    for(int i=0;i<NB;++i){
        X internal=X::Zero();Incidence& set=links[i];
        for(int k=0;k<set.count;++k){
            auto& x=set.e[k];
            internal.noalias()-=x.J.transpose()*rhs.segment<6>(x.row);
        }
        F[i]+=internal.head<3>();T[i]+=internal.tail<3>();
    }
    double flux[NL];
    for(int k=0;k<count;++k){
        int j=live[k];
        force[j]=rhs.segment<3>(6*k).norm();
        flux[k]=cond[j]*(temp[b[j]]-temp[a[j]])*H;
    }
    for(int k=0;k<count;++k){int u=a[live[k]];temp[u]+=flux[k]/(3770*mass[u]);}
    for(int k=0;k<count;++k){int d=b[live[k]];temp[d]-=flux[k]/(3770*mass[d]);}
    return ntear;
}

// Same projected impulse iteration, same active points, force cap, tolerance and sweep count.
extern "C" void friction(void** p,int count,double reg,double mu) {
    auto speed=(double*)p[0],loads=(double*)p[1],J=(double*)p[2],B=(double*)p[3],W=(double*)p[4];
    auto inv=(double*)p[5],bias=(double*)p[6],eff=(double*)p[7];
    for(int it=0;it<32;++it){
        double change=0.;
        for(int i=0;i<count;++i){
            double u[3]={},d[3],s[2];
            for(int j=0;j<3;++j)for(int k=0;k<6;++k)u[j]+=J[i*18+j*6+k]*speed[k];
            auto f=loads+3*i;
            const double normal=std::max(0.,f[2]-eff[i]*(u[2]+bias[i]+reg*f[2]));
            d[2]=normal-f[2];
            for(int j=0;j<2;++j)s[j]=f[j]-(inv[i*4+2*j]*(u[0]+W[9*i+2]*d[2])+inv[i*4+2*j+1]*(u[1]+W[9*i+5]*d[2]));
            double scale=std::min(1.,mu*normal/std::max(1.e-15,std::hypot(s[0],s[1])));
            for(int j=0;j<2;++j)d[j]=s[j]*scale-f[j];
            for(int k=0;k<6;++k)for(int j=0;j<3;++j)speed[k]+=B[i*18+k*3+j]*d[j];
            for(int j=0;j<3;++j){ f[j]+=d[j];change=std::max(change,std::abs(d[j])); }
        }
        if(change<1.e-10)break;
    }
}

// Swept clearance against the infinite top plane only rejects states that
// cannot reach any finite support point. Near the surface the full wooden
// board geometry, grouping and friction solve are always evaluated in Python.
extern "C" double clearance(void** p,int n,double z,double mass) {
    const auto tool=(V*)p[0],pos=(V*)p[1];
    const auto raw=(double*)p[2];
    const M R=Map<const Matrix<double,3,3,RowMajor>>(raw);
    double gap=INFINITY,closest=INFINITY;
    auto v=(V*)p[3],w=(V*)p[4],F=(V*)p[5],T=(V*)p[6],diag=(V*)p[7];
    double normal=v->z()-9.81*H+H*F->z()/mass;
    V spin=(*w)*(1.-.15*H)+H*(R*diag->cwiseInverse().asDiagonal()*R.transpose()*(*T));
    for(int i=0;i<n;++i){
        V r=R*tool[i];
        double g=pos->z()+r.z()-z;
        double vn=normal+r.y()*spin.x()-r.x()*spin.y();
        gap=std::min(gap,g);
        closest=std::min(closest,g+H*std::min(vn,0.));
    }
    return closest>.000080001 ? gap : -INFINITY;
}

// Contact is evaluated at both sets of eleven material points of an active
// seam. No hit is inferred from a target, work threshold, or elapsed time.
extern "C" int bevel(void** p,int j,int n,double edge_x) {
    auto pos=(V*)p[0],vel=(V*)p[1],spin=(V*)p[2];
    auto q=(double*)p[3];auto a=(I*)p[4],b=(I*)p[5];
    auto off=(V*)p[6],sites=(V*)p[7],com=(V*)p[8];
    auto profile=(double*)p[9],slope=(double*)p[10],mass=(double*)p[11],temp=(double*)p[12];
    auto work=(double*)p[13],damage=(double*)p[14];auto F=(V*)p[15],T=(V*)p[16];
    auto contacts=(double*)p[17],summary=(double*)p[18];
    const int u=a[j],d=b[j];
    const M A=Map<const Q>(q+4*u).toRotationMatrix(),B=Map<const Q>(q+4*d).toRotationMatrix();
    const M R=Map<const Q>(q+80).toRotationMatrix();
    int hits=0;
    double total=0.,spent=0.;
    for(int e=0;e<22;++e){
        const int k=22*j+e;
        if(damage[k]>=1.)continue;
        const V pt=.5*((A*(sites[k]-off[u])+pos[u])+(B*(sites[k]-off[d])+pos[d]));
        const V local=R.transpose()*(pt-pos[20])+*com;
        double x=local.y()+.094;
        if(x<profile[0] || x>profile[2*(n-1)])continue;
        int m=0;
        while(m<n-2 && x>profile[2*m+2])++m;
        auto base=profile+2*m;
        double f=(x-base[0])/(base[2]-base[0]);
        double depth=local.z()-(base[1]+(base[3]-base[1])*f+.034);
        double lateral=std::abs(local.x()-edge_x);
        double width=.00015+std::max(0.,depth)*.18;
        if(depth<=0. || depth>=.008 || lateral>width)continue;
        V normal=R*V(0.,-(slope[m]+(slope[m+1]-slope[m])*f),1.);
        normal.normalize();
        auto speed=[&](int i)->V{return vel[i]+spin[i].cross(pt-pos[i]);};
        double rate=normal.dot(.5*(speed(u)+speed(d))-speed(20));
        double intrusion=std::max(0.,depth-std::max(0.,lateral-.00015)/.18);
        double force=std::min(.095,45*intrusion);
        double energy=force*std::max(0.,rate)*H;
        total+=force;spent+=energy;work[k]+=energy;
        damage[k]=std::min(1.,work[k]/.000085);
        V load=force*normal;
        F[20]+=load;T[20]+=(pt-pos[20]).cross(load);
        for(int i:{u,d}){F[i]-=.5*load;T[i]-=.5*(pt-pos[i]).cross(load);}
        auto item=contacts+10*hits++;
        item[0]=e;Map<V>(item+1)=pt;
        item[4]=depth;item[5]=lateral;item[6]=width;item[7]=rate;item[8]=force;item[9]=energy;
    }
    if(hits){
        for(int i:{u,d}){
            double heat=.30*spent+.175*total*(temp[20]-temp[i])*H;
            temp[i]+=heat/(mass[i]*3770);
            temp[20]-=(heat-.5*spent)/(mass[20]*480);
        }
        summary[0]=total;summary[1]=spent;
    }
    return hits;
}
