// A ticket's paper bond is the same four viscoelastic patches as in the
// original closure law. World positions, velocities, angular velocities and
// offsets belong to the current native solve. No transform is prescribed.
namespace ticket {
struct V { double x,y,z; };
inline V get(const double* v) { return {v[0],v[1],v[2]}; }
inline void put(double* d,V v) { d[0]=v.x;d[1]=v.y;d[2]=v.z; }
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator*(V a,double k){return {a.x*k,a.y*k,a.z*k};}
inline double sq(V a){return a.x*a.x+a.y*a.y+a.z*a.z;}
inline V cap(V a,double limit){
    double d=sq(a);return d>limit*limit?a*(limit/std::sqrt(d)):a;
}
inline V cross(V a,V b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
inline V apply(const double *r,V v){
    return {r[0]*v.x+r[1]*v.y+r[2]*v.z,r[3]*v.x+r[4]*v.y+r[5]*v.z,
            r[6]*v.x+r[7]*v.y+r[8]*v.z};
}
inline V unapply(const double *r,V v){
    return {r[0]*v.x+r[3]*v.y+r[6]*v.z,r[1]*v.x+r[4]*v.y+r[7]*v.z,
            r[2]*v.x+r[5]*v.y+r[8]*v.z};
}
inline V response(V e,V v,double k,double b,double dt){
    return (e*k+v*(b+k*dt))*(1./(1.+b*dt+k*(dt*dt)));
}
// Principal logarithm of the relative rotation rb * inverse(rt). Both inputs
// are native XYZW unit quaternions up to a scale which cancels in atan2.
inline V rotation_error(const double* rb,const double* rt){
    V a=get(rb),b=get(rt);
    V x=a*rt[3]-b*rb[3]-cross(a,b);
    double w=rb[3]*rt[3]+a.x*b.x+a.y*b.y+a.z*b.z;
    if (w<0) { w=-w;x=x*(-1.); }
    double d=std::sqrt(sq(x));
    return d>0?x*(2.*std::atan2(d,w)/d):V{0.,0.,0.};
}
}
extern "C" void paper_bonds(const double* pose,const double* frame,
        const double* rate,const double* spin,const int* bindings,
        const double* offsets,const double* masses,const double* patches,
        double* output,double dt,int n){
    using namespace ticket;
    for(int i=0;i<n;++i){
        int ib=bindings[2*i],it=bindings[2*i+1];
        auto rb=frame+ib*9,rt=frame+it*9;
        auto base=pose+ib*7,top=pose+it*7;
        V off=apply(rb,get(offsets+i*3));
        V err=get(base)+off-get(top);
        double* out=output+i*25;
        out[0]=std::sqrt(sq(err));
        if(out[0]>.010)continue;
        V wb=get(spin+ib*3),wt=get(spin+it*3);
        V rv=get(rate+ib*3)+cross(wb,off)-get(rate+it*3);
        double mass=masses[2*i],lid=masses[2*i+1];
        V f=cap(response(err,rv,9000.,145.,dt)*(mass*lid/(mass+lid)),.15);
        V theta=rotation_error(base+3,top+3);
        V moment=cap(response(theta,wb-wt,560.,27.,dt)*(mass*(.016*.016)),.023);
        auto patch=patches+i*24;
        V lever=apply(rt,get(patch));
        V local=unapply(rt,moment-cross(lever,f));
        V torsion=apply(patch+15,local);
        for(int j=0;j<4;++j){
            V arm=get(patch+3+3*j);
            put(out+1+6*j,get(top)+lever+apply(rt,arm));
            put(out+4+6*j,f*.25+apply(rt,cross(torsion,arm)));
        }
    }
}
