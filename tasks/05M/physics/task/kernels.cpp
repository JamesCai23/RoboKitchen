// Numeric kernels for the existing 05M USD geometry and native PhysX sweeps.
// The C++ path uses the same 25 ms substep and collision tolerances as glaze52.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <limits>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <utility>
#include <memory>
namespace py=pybind11;
using namespace pybind11::literals;
using std::min; using std::max;
using V=std::array<double,3>;
using Mat=std::array<V,3>;
using std::string;
template<class T> using Array=py::array_t<T,py::array::c_style|py::array::forcecast>;
constexpr double inf=std::numeric_limits<double>::infinity(), pi=3.141592653589793;
inline V operator+(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
inline V operator-(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline V operator*(V a,double f){return {a[0]*f,a[1]*f,a[2]*f};}
inline V operator/(V a,double f){return {a[0]/f,a[1]/f,a[2]/f};}
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double norm2(V v){return dot(v,v);}
inline double norm(V v){return std::sqrt(norm2(v));}
inline V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline V rot(const Mat& a,V v){return {dot(a[0],v),dot(a[1],v),dot(a[2],v)};}
inline V inv(const Mat& a,V v){return a[0]*v[0]+a[1]*v[1]+a[2]*v[2];}
inline V turn(V omega,double t,V v){
    double s=norm(omega);
    if (s==0 || t==0) return v;
    V axis=omega/s;
    double h=std::sin(.5*s*t);
    return v+cross(axis,v)*std::sin(s*t)+cross(axis,cross(axis,v))*(2*h*h);
}
inline V vec(py::handle a){
    py::sequence s=py::reinterpret_borrow<py::sequence>(a);
    return {s[0].cast<double>(),s[1].cast<double>(),s[2].cast<double>()};
}
template<class T> inline V vec(const T *a){return {a[0],a[1],a[2]};}
inline py::array_t<double> array(V v){return py::array_t<double>(3,v.data());}
struct Box{
    V lo{inf,inf,inf}, hi{-inf,-inf,-inf};
    void add(V v){for(int j=0;j<3;++j){lo[j]=min(lo[j],v[j]);hi[j]=max(hi[j],v[j]);}}
    double dist2(V p) const {
        double d=0;
        for(int j=0;j<3;++j){double e=max(0.,max(lo[j]-p[j],p[j]-hi[j]));d+=e*e;}
        return d;
    }
};
inline double tri_dist(V a,V b,V c,V p) {
    V ab=b-a, ac=c-a, n=cross(ab,ac), r=p-a;
    double area=norm2(n);
    if(area>1e-24){
        double u=dot(cross(r,ac),n), v=dot(cross(ab,r),n);
        if(u>=0 && v>=0 && u+v<=area) return std::pow(dot(n,r),2)/area;
    }
    double best=inf;
    for(auto pair:{std::pair{a,b},std::pair{b,c},std::pair{c,a}}){
        V e=pair.second-pair.first, q=p-pair.first;
        double t=std::clamp(dot(e,q)/max(1e-20,norm2(e)),0.,1.);
        best=min(best,norm2(q-e*t));
    }
    return best;
}
// Index the frozen surface while the native camera is rendering. Each box
// encloses actual triangles, including the collars between jet segments.
struct OpticalIndex {
    Array<float> vertices;
    Array<int> faces;
    struct Span{int first,last;Box box;};
    std::vector<Span> spans;
    std::vector<Span> blocks;
    OpticalIndex(Array<float> v,Array<int> f,Array<int> owner):vertices(v),faces(f){
    if(vertices.ndim()!=2 || vertices.shape(1)!=3 || faces.ndim()!=2 || faces.shape(1)!=3 ||
       !faces.shape(0) || faces.shape(0)!=owner.size())
        throw std::invalid_argument("bad optical buffer");
    const auto *idx=faces.data(); const auto *pts=vertices.data();
    for(int j=0;j<faces.shape(0);j++){
        bool start=!j || owner.data()[j]!=owner.data()[j-1];
        if(start)spans.push_back({int(blocks.size()),0,{}});
        if(start || j-blocks.back().first==12)blocks.push_back({j,j,{}});
        auto& b=blocks.back();b.last=j+1;
        spans.back().last=int(blocks.size());
        for(int k=0;k<3;k++){
            int i=idx[3*j+k];if(i<0 || i>=vertices.shape(0)) throw std::invalid_argument("bad optical index");
            b.box.add(vec(pts+3*i));
        }
    }
    for(auto& s:spans)for(int k=s.first;k<s.last;++k){
        s.box.add(blocks[k].box.lo);
        s.box.add(blocks[k].box.hi);
    }
    }
    py::tuple query(Array<double> xyz)const{
    if(xyz.ndim()!=2 || xyz.shape(1)!=3)throw std::invalid_argument("bad optical rays");
    const auto *idx=faces.data(); const auto *pts=vertices.data();
    py::array_t<int> best(xyz.shape(0)); py::array_t<double> dist(xyz.shape(0));
    for(int i=0;i<xyz.shape(0);++i){
        V p=vec(xyz.data()+3*i);
        double minimum=inf; int start=0;
        for(int j=0;j<(int)spans.size();++j){
            double d=spans[j].box.dist2(p);
            if(d<minimum){minimum=d;start=j;}
        }
        int id=-1;double d=inf;
        for(int j=-1;j<(int)spans.size();++j){
            if(j==start)continue;
            auto& s=spans[j<0?start:j]; if(s.box.dist2(p)>d+1e-22)continue;
            for(int l=s.first;l<s.last;l++){
                const auto& b=blocks[l];
                if(b.box.dist2(p)>d+1e-18)continue;
                for(int k=b.first;k<b.last;k++){
                    auto* t=idx+3*k;
                    double gap=tri_dist(vec(pts+3*t[0]),vec(pts+3*t[1]),vec(pts+3*t[2]),p);
                    if(gap<d || (gap==d && k<id)){d=gap;id=k;}
                }
            }
        }
        if(id<0) throw std::runtime_error("no optical face");
        best.mutable_data()[i]=id;dist.mutable_data()[i]=std::sqrt(d);
    }
    return py::make_tuple(best,dist);
    }
};
py::tuple nearest(Array<float> vertices,Array<int> faces,Array<int> owner,Array<double> xyz){
    return OpticalIndex(vertices,faces,owner).query(xyz);
}
py::tuple extent(Array<float> points){
    if(points.ndim()!=2 || points.shape(1)!=3 || !points.shape(0))
        throw std::invalid_argument("bad surface coordinates");
    Box b;
    for(ssize_t j=0;j<points.shape(0);j++)b.add(vec(points.data()+3*j));
    return py::make_tuple(b.lo,b.hi);
}
struct Hull{
    string path; Box box;std::vector<V> normals,first,edges;std::vector<double> offsets;
    explicit Hull(string name,py::object sample):path(name){
        auto data=sample.attr("convex").cast<py::tuple>();
        normals=data[0].cast<std::vector<V>>();offsets=data[1].cast<std::vector<double>>();
        first=data[2].cast<std::vector<V>>(); edges=data[3].cast<std::vector<V>>();
        for(V point:first)box.add(point);
        if(normals.empty()||normals.size()!=offsets.size()||first.empty()||first.size()!=edges.size())
            throw std::invalid_argument("invalid USD hull "+path);
    }
    double distance(V p,V& normal)const{
        double gap=-inf;
        for(size_t j=0;j<normals.size();++j){
            double g=dot(normals[j],p)+offsets[j]; if(g>gap){gap=g;normal=normals[j];}
        }
        if(gap<=0)return gap;
        V witness=p-normal*gap;
        for(size_t j=0;j<normals.size();++j) if(dot(normals[j],witness)+offsets[j]>1e-10){
            double best=inf; V nearest{};
            for(size_t k=0;k<edges.size();++k){
                V r=p-first[k],e=edges[k];double t=std::clamp(dot(r,e)/norm2(e),0.,1.);
                V d=r-e*t;
                if(norm2(d)<best){best=norm2(d);nearest=d;}
            }
            double length=norm(nearest);
            if(length)normal=nearest/length;
            return length;
        }
        return gap;
    }
};
// Exact authored cylinder, capsule or convex section in actor coordinates.
// Native PhysX still supplies each finite sweep and every competing candidate.
// A converged witness at t=0 is already the earliest possible contact.
struct Section {
    std::unique_ptr<Hull> hull;
    V center{},axis{},fallback{};
    double half=0.,radius=0.;
    bool capsule=false,box=false;
    Mat box_axes{};
    V extent{};
    explicit Section(py::object sample){
        if(py::hasattr(sample,"box")){
            auto args=sample.attr("box").cast<py::tuple>();
            center=vec(args[0]);box_axes=args[1].cast<Mat>();extent=vec(args[2]);box=true;
        }else if(py::hasattr(sample,"convex")){
            hull=std::make_unique<Hull>("section",sample);
        }else{
            auto args=sample.attr("analytic").cast<py::tuple>();
            center=vec(args[0]);axis=vec(args[1]);fallback=vec(args[2]);
            half=args[3].cast<double>();radius=args[4].cast<double>();
            capsule=args[5].cast<bool>();
        }
    }
    double sample(V p,V& normal)const{
        if(hull)return hull->distance(p,normal);
        if(box){
            V q=rot(box_axes,p-center),delta{};
            double largest=-inf;int face=0;
            for(int i=0;i<3;++i){
                double e=std::abs(q[i])-extent[i];
                if(e>largest){largest=e;face=i;}
                delta[i]=std::copysign(max(e,0.),q[i]);
            }
            if(largest<=0.){
                normal=q[face]>=0.?box_axes[face]:box_axes[face]*(-1.);
                return largest;
            }
            double length=std::hypot(delta[0],delta[1],delta[2]);
            normal=inv(box_axes,delta)/length;
            return length;
        }
        V d=p-center;double s=dot(d,axis);
        V side=d-axis*s,cap=axis*(s-std::clamp(s,-half,half));
        if(capsule){
            V v=side+cap;double l=std::hypot(v[0],v[1],v[2]);
            normal=l?v/l:fallback;
            return l-radius;
        }
        double w=std::hypot(side[0],side[1],side[2]);
        V radial=w?side/w:fallback;
        if(std::abs(s)<=half || w<=radius){
            if(std::abs(s)-half>w-radius){normal=s>=0?axis:axis*(-1);return std::abs(s)-half;}
            normal=radial;return w-radius;
        }
        V delta=radial*(w-radius)+cap;
        double l=std::hypot(delta[0],delta[1],delta[2]);
        normal=delta/l;
        return l;
    }
    // Exactly the same support-plane iteration for a unique sweep witness
    // and for narrow.refine's competing candidates.
    enum Outcome {contact, separated, unresolved};
    Outcome trace(V p,V v,V a,double duration,double radius,V origin,const Mat& axes,bool moving,
                  double& t,double& dist,V& normal,V& point)const{
        t=0.;
        for(int k=0;k<16;k++){
            point=p+v*t+a*.5*t*t;
            dist=sample(moving?inv(axes,point-origin):point,normal);
            if(moving)normal=rot(axes,normal);
            double gap=dist-radius;
            if(gap<=.000002)return contact;
            double vn=dot(v+a*t,normal),an=dot(a,normal);
            double disc=vn*vn-2*an*gap;
            if(disc<=0. || (vn>=0. && an>=0.))return separated;
            double speed=std::sqrt(disc);
            t+=vn<0.?2*gap/(speed-vn):(-vn-speed)/an;
            if(t>duration)return separated;
        }
        return unresolved;
    }
    py::object solve(V p,V v,V a,double duration,double radius,V origin,Mat axes,bool moving)const{
        double t,d;V n{},point{};
        auto result=trace(p,v,a,duration,radius,origin,axes,moving,t,d,n,point);
        if(result==contact)return py::make_tuple(t,d,d-radius,array(n),array(point));
        if(result==separated)return py::none();
        return py::bool_(false);
    }
};
struct Hit{
    bool hit=false;
    string path;
    int owner=-1;
    double elapsed=inf,distance=inf,gap=0;
    V point{}, normal{},surface_v{},lever{};
    bool refined=false;
};
// Per-stage immutable collider sections. Actor poses are fetched anew in
// Flight and are never cached here.
struct Sections {
    std::unordered_map<string,std::pair<int,Section>> shapes;
    void add(string path,int owner,py::object sample){
        shapes.emplace(path,std::make_pair(owner,Section(sample)));
    }
};
struct Arm{
    std::vector<Hull> parts;
    V origin{},linear{},w{};Mat axes{};double spin=0,z_span=0;
    explicit Arm(py::object arm){
        for(auto item:arm.attr("parts")){
            auto pair=py::reinterpret_borrow<py::tuple>(item);
            parts.emplace_back(pair[0].cast<string>(),py::reinterpret_borrow<py::object>(pair[1]));
        }
    }
    void fetch(py::object arm){
        origin=vec(arm.attr("origin"));linear=vec(arm.attr("linear"));w=vec(arm.attr("w"));
        spin=norm(w);axes=arm.attr("axes").cast<Mat>();z_span=arm.attr("z_span").cast<double>();
    }
    Hit first(V pos,V velocity,V a,double dt,double radius)const {
        constexpr double eps=5.e-8;
        Hit best;
        V r0=pos-origin+linear*dt,v0=velocity-linear,r1=r0+(v0+a*(.5*dt))*dt;
        V q0=inv(axes,turn(w,dt,r0)),q1=inv(axes,r1);
        double g=norm(a),speed=max(norm(v0),norm(v0+a*dt));
        double reach=max(norm(r0),norm(r1))+g*dt*dt/8;
        double bound=g+spin*(2*speed+spin*reach),pad=radius+eps+bound*dt*dt/8;
        double limit=dt;
        for(const Hull& part:parts){
            bool disjoint=false;
            for(int j=0;j<3;++j) disjoint |= part.box.lo[j]>max(q0[j],q1[j])+pad || part.box.hi[j]<min(q0[j],q1[j])-pad;
            if(disjoint)continue;
            double t=0;int k=0;
            for(;k<48;k++){
                V r=r0+(v0+a*(.5*t))*t,n{};
                double d=part.distance(inv(axes,turn(w,dt-t,r)),n),gap=d-radius;
                V normal=turn(w,t-dt,rot(axes,n));
                double vn=dot(v0+a*t-cross(w,r),normal);
                if(gap<0 || (gap<=eps && vn<=0)){
                    if(!best.hit || t<limit || (t==limit && gap<best.gap)){
                        V center=pos+(velocity+a*(.5*t))*t,lever=r-normal*d;
                        best={true,part.path,11,t,norm(center-pos),gap,center-normal*d,normal,
                              linear+cross(w,lever),lever,true};
                        limit=t;
                    }
                    break;
                }
                double left=limit-t;
                if(left<=0 || gap+left*(vn-.5*bound*left)>0) break;
                double root=std::sqrt(vn*vn+2*bound*gap);
                t=min(limit,t+(vn<0? 2*gap/(root-vn):(root+vn)/bound));
            }
            if(k==48)throw std::runtime_error("unresolved arm contact "+part.path);
        }
        return best;
    }
};
// Contact queries stay with the native PhysX scene. Only arithmetic between
// queries moves to C++. Near-origin sweeps still go through narrow.refine,
// including its all-hit fallback and its signed concave mesh treatment.
struct Flight {
    Arm& arm;
    const Sections& sections;
    const double *axes;
    int initial=0;
    py::object pump,host,query,sweep,ray,refine,behind,alternatives;
    py::list events,passages;py::dict reactions,exchange;
    std::unordered_map<string,int> actor;
    double *pt,*vel,*vol,*temp,*pan,*age,*rinsed,*body,*lin,*ang;
    bool *splashed,*leaving,*pending;
    uint32_t* serial;uint16_t* dishes;
    double breakup;
    int capacity, refined=0, pinned=0;
    static constexpr double h=.025, receiver=.110,center=-.461,half_slot=.015,lip=.123;
    static constexpr V gravity={0.,0.,-9.81};
    template<class T> static T* data(py::object obj,const char* name,int n){
        py::array a=obj.attr(name).cast<py::array>();
        if(!a.dtype().is(py::dtype::of<T>()) || !(a.flags() & py::array::c_style) || a.size()!=n)
            throw std::invalid_argument(string("unexpected field ")+name);
        return static_cast<T*>(a.mutable_data());
    }
    Flight(Arm& a,py::object p,py::object l,py::object r,py::object b,py::object others):
        arm(a),sections(p.attr("sections").cast<const Sections&>()),pump(p),host(l),query(p.attr("query")),sweep(query.attr("sweep_sphere_closest")),
        ray(query.attr("raycast_closest")),refine(r),behind(b),alternatives(others),events(p.attr("events")),
        passages(p.attr("passages")),reactions(p.attr("reactions")),exchange(p.attr("exchange")),
        actor(l.attr("actor_indices").cast<std::unordered_map<string,int>>()){
        capacity=py::len(p.attr("ml"));
        pt=data<double>(p,"pt",capacity*3);vel=data<double>(p,"v",capacity*3);
        vol=data<double>(p,"ml",capacity);temp=data<double>(p,"C",capacity);
        pan=data<double>(p,"pan_time",capacity);age=data<double>(p,"age",capacity);
        rinsed=data<double>(p,"rinsed",8);serial=data<uint32_t>(p,"serial",capacity);
        dishes=data<uint16_t>(p,"dishes",capacity);splashed=data<bool>(p,"splashed",capacity);
        leaving=data<bool>(p,"leaving_pan",capacity);pending=data<bool>(p,"port_pending",capacity);
        axes=data<double>(l,"axes",14*9);
        body=data<double>(l,"p",14*7);lin=data<double>(l,"v",14*3);ang=data<double>(l,"w",14*3);
        breakup=p.attr("break_age").cast<double>();
    }
    static void append(py::dict& d,int k,py::tuple row){
        py::int_ key(k);
        if(!d.contains(key))d[key]=py::list();
        py::reinterpret_borrow<py::list>(d[key]).append(row);
    }
    void reaction(int owner,int i,V point,V impulse){
        if(owner>=0)append(reactions,owner,py::make_tuple(i,array(point),array(impulse)));
    }
    // Every additional primitive is still supplied by the same all-hit sweep.
    // Resolve its signed support plane directly when the first contact cannot
    // change. Ambiguous ties, unknown shapes and mesh queries keep full refinement.
    bool dominated(const py::dict &candidates,V p,V v,V a,double dt,double radius,V dir,
                   double distance) const {
        for(auto row:candidates){
            py::dict other=py::reinterpret_borrow<py::dict>(row.second);
            double d=other["distance"].cast<double>();
            if(d>=.00025){
                if(!(d>distance+1.e-12))return false;
                continue;
            }
            auto shape=sections.shapes.find(py::cast<string>(row.first));
            if(shape==sections.shapes.end())return false;
            auto owner=actor.find(py::cast<string>(other["rigidBody"]));
            int k=owner==actor.end()?-1:owner->second;
            if(k!=shape->second.first)return false;
            Mat R{}; V origin{},n{},q{};
            if(k>=0){
                for(int j=0;j<3;j++)R[j]=vec(axes+9*k+3*j);
                origin=vec(body+7*k);
            }
            double t,h;
            auto state=shape->second.second.trace(p,v,a,dt,radius,origin,R,k>=0,t,h,n,q);
            if(state==Section::separated)continue;
            if(state!=Section::contact || t==0. || !(dot(q-p,dir)>distance+1.e-12))return false;
        }
        return true;
    }
    Hit contact(V p,V v,V a,V travel,double dt,double length,V dir,double radius){
        Hit x;
        if(length<1e-10)return x;
        py::dict raw=(radius ? sweep(radius,p,dir,length,true):ray(p,dir,length,true)).cast<py::dict>();
        if(!raw["hit"].cast<bool>())return x;
        if(string(py::str(raw["collision"])).find("/World/sprayArm/")==0){
            raw=behind(query,raw,array(p),array(dir),length,radius);
            if(!raw["hit"].cast<bool>())return x;
        }
        if(radius && raw["distance"].cast<double>()<.00025){
            ++refined;
            // Same earliest-hit rule as narrow.refine. An actual contact at
            // t=0 cannot be preceded by another sweep hit. For t>0, ask
            // PhysX for ALL competing primitives before accepting any result.
            py::object others=py::none();
            const string path=py::str(raw["collision"]);
            auto found=sections.shapes.find(path);
            if(found!=sections.shapes.end()){
                auto body_id=actor.find(string(py::str(raw["rigidBody"])));
                int i=body_id==actor.end()?-1:body_id->second;
                if(i==found->second.first){
                    Mat R{};V origin{},normal{},centre{};
                    if(i>=0){
                        for(int k=0;k<3;++k)R[k]=vec(axes+9*i+3*k);
                        origin=vec(body+7*i);
                    }
                    double t,d;
                    auto state=found->second.second.trace(p,v,a,dt,radius,origin,R,i>=0,t,d,normal,centre);
                    if(state==Section::contact && t==0.)++initial;
                    else if(state!=Section::unresolved)others=alternatives(query,path,radius,p,travel);
                    double witness=state==Section::contact?std::clamp(dot(centre-p,dir),0.,length):inf;
                    if(state!=Section::unresolved && (others.is_none() || py::len(others)==0 ||
                        dominated(py::reinterpret_borrow<py::dict>(others),p,v,a,dt,radius,dir,witness))){
                        if(state==Section::separated)return x;
                        x.hit=x.refined=true;x.path=path;x.owner=i;
                        x.gap=d-radius;x.elapsed=t;
                        x.distance=t==0.?0.:std::clamp(dot(centre-p,dir),0.,length);
                        x.normal=normal;x.point=centre-normal*d;
                        if(i>=0)x.surface_v=vec(lin+3*i)+cross(vec(ang+3*i),x.point-vec(body+7*i));
                        return x;
                    }
                }
            }
            raw=refine(pump,host,raw,array(p),array(v),array(a),dt,radius,array(travel),others);
            if(!raw["hit"].cast<bool>())return x;
        }
        x.hit=true; x.path=string(py::str(raw["collision"]));
        auto it=actor.find(string(py::str(raw["rigidBody"])));
        if(it!=actor.end())x.owner=it->second;
        x.distance=raw["distance"].cast<double>();
        x.point=vec(raw["position"]);x.normal=vec(raw["normal"]);
        if(raw.contains("elapsed")){
            x.refined=true;x.elapsed=raw["elapsed"].cast<double>();x.gap=raw["gap"].cast<double>();
        } else {
            if(radius && x.distance<.000002)throw std::runtime_error("unsupported overlap "+x.path);
            if(dot(x.normal,dir)>0)x.normal=x.normal*(-1);
            double f=std::clamp(x.distance/length,0.,1.); x.elapsed=f*dt;
            if(f>0 && f<1){
                double forward=dot(v,dir);
                double speed=std::sqrt(max(0.,forward*forward+2*dot(a,dir)*x.distance));
                if(speed+forward>1e-12)x.elapsed=min(dt,2*x.distance/(speed+forward));
            }
        }
        if(raw.contains("surface_v"))x.surface_v=vec(raw["surface_v"]);
        else if(x.owner>=0)x.surface_v=vec(lin+3*x.owner)+cross(vec(ang+3*x.owner),x.point-vec(body+7*x.owner));
        return x;
    }
    void fly(int i,double dt){
        if(i<0 || i>=capacity)throw std::invalid_argument("bad parcel index");
        if(dt<=1e-9 || pan[i]>=0)return;
        double ml=vol[i],mass=.001*ml,radius=std::cbrt(3*ml*1e-6/(4*pi));
        auto id=serial[i]; V p=vec(pt+3*i),v=vec(vel+3*i),a=gravity;
        int overlaps=0, contacted=0; Hit support;
        auto save=[&]{std::copy(p.begin(),p.end(),pt+3*i);std::copy(v.begin(),v.end(),vel+3*i);};
        for(int bounce=0;;bounce++){
            if(bounce>=24) throw std::runtime_error("unresolved spray contacts for "+std::to_string(id));
            V travel=v*dt+a*(.5*(dt*dt));double length=norm(travel);
            if(leaving[i] && std::abs(p[0]-center)+radius<half_slot && p[2]<lip-radius)leaving[i]=false;
            bool finite=(splashed[i] || !pending[i]) && !leaving[i];
            double probe=splashed[i] || age[i]>breakup ? radius : .00110*std::cos(pi/16);
            double pad=arm.z_span+probe+std::abs(a[2])*dt*dt/8;
            Hit arm_hit;
            if(min(p[2],p[2]+travel[2])<=arm.origin[2]+pad && max(p[2],p[2]+travel[2])>=arm.origin[2]-pad)
                arm_hit=arm.first(p,v,a,dt,finite?probe:0.);
            auto load=[&](double step,double time){
                if(!support.hit)return;
                V j=(gravity-a)*mass*step;
                reaction(support.owner,i,support.point,j);
                events.append(py::make_tuple("surface_load",id,support.path,support.point,ml,j,time));
            };
            if(length<1.e-10 && !arm_hit.hit){load(dt,1.);v=v+a*dt;p=p+travel;break;}
            V dir=travel/max(length,1.e-15);
            Hit hit=contact(p,v,a,travel,dt,length,dir,finite?probe:0.);
            if(arm_hit.hit && (!hit.hit || arm_hit.elapsed<=hit.elapsed))hit=arm_hit;
            double elapsed=hit.hit?hit.elapsed:dt;
            if(!(elapsed>=0 && elapsed<=dt)) throw std::runtime_error("invalid flight interval");
            V section{};bool collected=false;
            if(travel[2]<0 && p[2]>=receiver && p[2]+travel[2]<=receiver){
                double height=p[2]-receiver;
                double speed=std::sqrt(max(0.,v[2]*v[2]-2*a[2]*height));
                double arrives=v[2]>0 && a[2]<0?(v[2]+speed)/-a[2]:2*height/max(1e-12,speed-v[2]);
                if(arrives<=elapsed){
                    section=p+v*arrives+a*.5*arrives*arrives;
                    if(std::abs(section[0]-center)<half_slot && section[1]>=-.353 && section[1]<=.057){
                        elapsed=arrives;collected=true;
                    }
                }
            }
            double f=elapsed/dt;
            if(pending[i])passages.append(py::make_tuple(i,id,ml,p,p+v*elapsed+a*.5*elapsed*elapsed,dt,dt-elapsed,a));
            load(elapsed,1.-(1.-f)*dt/h);
            if(collected){pump.attr("receive")(i,array(section),array(v+a*elapsed),1.-(dt-elapsed)/h);return;}
            if(!hit.hit){p=p+travel;v=v+a*dt;break;}
            v=v+a*(f*dt);a=gravity;support.hit=false;dt*=1.-f;
            overlaps=hit.distance<.00025?overlaps+1:0;
            const int owner=hit.owner; V n=hit.normal,q=hit.point,sv=hit.surface_v;
            if(owner==11)events.append(py::make_tuple("arm_surface",id,hit.path,q,n,sv,hit.gap,1.-dt/h));
            if(hit.refined && !hit.elapsed)
                events.append(py::make_tuple("overlap_surface",id,hit.path,q,n,sv,hit.gap,1.-dt/h,p,finite?probe:0.,v));
            V rel=v-sv;double vn=dot(rel,n);
            bool land=(hit.path=="/World/WashReturnLeft" || hit.path=="/World/WashReturnRight") && n[2]>.8;
            V next=v+(n*(-(land?1.:1.09)*min(0.,vn))-(rel-n*vn)*.38);
            V lifted=q+n*(radius+.00010);
            if(owner!=11 && !land && n[2]>0 && dt>1e-6){
                double away=dot(next-sv,n),normal_g=dot(gravity,n);
                if(away>=-1e-9 && away< -normal_g*dt){
                    V slide=next-n*away,tangent=gravity-n*normal_g,end=lifted+slide*dt+tangent*(.5*dt*dt);
                    py::dict witness=ray(end,n*(-1),radius+.00065,true);
                    if(witness["hit"].cast<bool>() && string(py::str(witness["collision"]))==hit.path &&
                        dot(vec(witness["normal"]),n)>.88){
                        next=slide;a=tangent;support=hit;
                    }
                }
            }
            V impulse=(v-next)*mass;v=next;splashed[i]=true;
            if(land){
                events.append(py::make_tuple("pan_impact",id,hit.path,q,ml,impulse,1.-dt/h));
                pan[i]=dt;p=q;save();return;
            }
            if(owner>=0){
                reaction(owner,i,q,impulse);
                int dish=owner<8 ? owner : owner>=12 ? owner-12 : -1;
                if(dish>=0 && !(contacted & (1<<owner))){
                    contacted|=1<<owner;
                    if(!(dishes[i] & (1<<dish))){rinsed[dish]+=ml;dishes[i]|=1<<dish;}
                    if(owner>=12 && host.attr("broken")[py::int_(dish)].cast<bool>()){
                        double heat_cap=4.18*ml,lip_cap=host.attr("lip_capacity")[py::int_(dish)].cast<double>();
                        double& lip_C=data<double>(host,"lip_C",2)[dish];
                        double heat=.21*(temp[i]-lip_C)*heat_cap/(1.+.21*heat_cap/lip_cap);
                        lip_C+=heat/lip_cap;temp[i]-=heat/heat_cap;
                    } else append(exchange,dish,py::make_tuple(i,array(q)));
                }
            }
            events.append(py::make_tuple("jet_contact",id,hit.path,q,ml,impulse,1.-dt/h));
            p=lifted;if(dt<=1e-10)break;
            if(finite && ((owner==11 && bounce>=2) || (owner!=11 && overlaps>=3))){
                V lever=hit.lever+n*radius;
                V slip=owner==11?v-arm.linear-cross(arm.w,lever):v-sv;
                double weber=997.*2*radius*norm2(slip)/.072;
                V acc=owner==11?gravity-cross(arm.w,cross(arm.w,lever)):gravity;
                V unsupported=acc-n*min(0.,dot(acc,n));
                if(weber<=2 && mass*norm(unsupported)<=2*pi*radius*.072){
                    V j;
                    if(owner==11){
                        V end=turn(arm.w,dt,lever),vf=arm.linear+cross(arm.w,end);
                        j=(v+gravity*dt-vf)*mass;p=arm.origin+end;v=vf;
                    } else {j=(slip+gravity*dt)*mass;p=q+n*radius;v=sv;}
                    reaction(owner,i,q,j);++pinned;
                    events.append(py::make_tuple("wet_pin",id,hit.path,q,ml,j,dt,weber,n));
                    break;
                }
            }
        }
        save();
        if(p[2]<receiver-.004 && vol[i]>0)throw std::runtime_error("parcel below pickup "+std::to_string(id));
    }
};
void advance(Arm& arm,py::object pump,py::object host,Array<int64_t> ids,Array<double> dt,
             py::object refine,py::object behind,py::object alternatives){
    if(ids.size()!=dt.size())throw std::invalid_argument("parcel interval mismatch");
    arm.fetch(pump.attr("arm"));
    Flight f(arm,pump,host,refine,behind,alternatives);
    for(int i=0;i<ids.size();++i)f.fly(ids.data()[i],dt.data()[i]);
    pump.attr("refinements")=pump.attr("refinements").cast<int>()+f.refined;
    pump.attr("initial_contacts")=pump.attr("initial_contacts").cast<int>()+f.initial;
    pump.attr("pins")=pump.attr("pins").cast<int>()+f.pinned;
}
// Same projected edge/rack clearance used at every original 25 ms fetch.
py::dict clearance(Array<double> xyz, Array<int> ia, Array<int> ib, Array<double> wire,
                   double z, double radius, double left, double right, double cross_top){
    if(xyz.ndim()!=2 || xyz.shape(1)!=3 || xyz.shape(0)<=0 || ia.size()!=ib.size() || wire.size()!=20)
        throw std::invalid_argument("invalid glaze or wire array");
    Box box;V low{};
    for(int i=0;i<xyz.shape(0);++i){
        V p=vec(xyz.data()+3*i);
        if(p[2]<box.lo[2])low=p;
        box.add(p);
    }
    py::dict out("plane_mm"_a=1000*(low[2]-z-radius),"cross_bound_mm"_a=1000*(low[2]-cross_top));
    if(low[2]<=z || box.lo[0]<left || box.hi[0]>right)return out;
    const double* ys=wire.data();
    if(!std::is_sorted(ys,ys+20))throw std::invalid_argument("unsorted basket wires");
    double limit=inf;
    for(int j=0;j<20;j++)limit=min(limit,std::hypot(low[1]-ys[j],low[2]-z));
    limit+=1e-10;
    double best=inf;V point{};int at=-1;
    for(int i=0;i<ia.size();i++){
        int u=ia.data()[i],v=ib.data()[i];
        if(u<0 || v<0 || u>=xyz.shape(0) || v>=xyz.shape(0))throw std::invalid_argument("invalid edge");
        V a=vec(xyz.data()+3*u),b=vec(xyz.data()+3*v);
        if(min(a[2],b[2])>z+limit)continue;
        // A wire cannot improve the current witness unless the edge's
        // projected Y interval reaches it. Bound Y with the minimum Z
        // separation, keeping original order and all ties at the boundary.
        double hmin=min(a[2],b[2])-z;
        double reach=min(limit,best+1.e-10);
        if(hmin>reach)continue;
        double span=std::sqrt(max(0.,reach*reach-hmin*hmin))+1.e-10;
        double lo=min(a[1],b[1])-span,hi=max(a[1],b[1])+span;
        V d=b-a;
        int begin=std::lower_bound(ys,ys+20,lo)-ys;
        for(int j=begin;j<20 && ys[j]<=hi;++j){
            if(min(a[1],b[1])>ys[j]+limit || max(a[1],b[1])<ys[j]-limit)continue;
            double y=a[1]-ys[j],h=a[2]-z;
            double t=std::clamp(-(y*d[1]+h*d[2])/max(1.e-30,d[1]*d[1]+d[2]*d[2]),0.,1.);
            double dist=std::hypot(y+t*d[1],h+t*d[2]);
            if(dist<best){best=dist;at=j;point=a+d*t;}
        }
    }
    if(at<0)throw std::runtime_error("no rack edge witness");
    out["gap_mm"]=1000*(best-radius);out["wire"]=at+750;out["point_m"]=py::cast(point);
    return out;
}

// Project an (r,z) point onto the original polyline, preserving the first
// minimum even when an optical sample lands exactly on a shared edge.
py::array_t<int64_t> inner_side(Array<double> radius,Array<double> z,Array<double> profile,int split) {
    if(radius.size()!=z.size()||profile.ndim()!=2||profile.shape(1)!=2||profile.shape(0)<2)
        throw std::invalid_argument("shell profile");
    py::array_t<int64_t> result(radius.size());
    const auto *p=profile.data();
    for(ssize_t i=0;i<radius.size();++i){
        int best=0;double ds=inf;
        for(ssize_t j=0;j<profile.shape(0)-1;++j){
            double x=radius.data()[i]-p[2*j],y=z.data()[i]-p[2*j+1];
            double dx=p[2*j+2]-p[2*j],dy=p[2*j+3]-p[2*j+1];
            double u=std::clamp((x*dx+y*dy)/max(1.e-16,dx*dx+dy*dy),0.,1.);
            x-=u*dx;y-=u*dy;
            double d=x*x+y*y;
            if(d<ds){ds=d;best=j;}
        }
        result.mutable_data()[i]=best>=split;
    }
    return result;
}
// Keep the causal, per-collision exchange order when a parcel touches the
// same body more than once in one 25 ms substep.
void ordered_transfer(Array<int64_t> ids,Array<int64_t> nodes,Array<double> volume,
                      Array<double> water,Array<double> heat,Array<double> cap){
    if(ids.size()!=nodes.size()||volume.size()!=water.size()||cap.size()!=heat.size())
        throw std::invalid_argument("exchange shape");
    for(ssize_t j=0;j<ids.size();++j){
        auto i=ids.data()[j],k=nodes.data()[j];
        if(i<0||k<0||i>=water.size()||k>=heat.size())throw std::out_of_range("exchange index");
        double ml=volume.data()[i],c=cap.data()[k];
        double &T=water.mutable_data()[i],&S=heat.mutable_data()[k];
        double q=.21*(T-S)*ml*4.18/(1.+.21*(ml*4.18)/c);
        S+=q/c;T-=q/(ml*4.18);
    }
}
void radiate(Array<double> tail,Array<double> mics,int start,Array<double> signal,Array<double> point,double gain,double speed){
    if(mics.size()!=6||point.size()!=3||tail.ndim()!=2||tail.shape(1)!=2)
        throw std::invalid_argument("stereo shape");
    for(int channel=0;channel<2;++channel){
        double d=norm(vec(mics.data()+3*channel)-vec(point.data()));
        int at=start+int(std::nearbyint(d*48000/speed));
        if(at<0||at+signal.size()>tail.shape(0))throw std::out_of_range("stereo pulse");
        double f=gain*.64/max(.30,d);
        for(ssize_t j=0;j<signal.size();++j)
            tail.mutable_data()[2*(at+j)+channel]+=signal.data()[j]*f;
    }
}
// Same ellipsoids, contact caps, facet order and point normals as the
// NumPy optical model. Fill the native float buffers in one traversal.
py::tuple jet_drops(Array<double> unit, Array<double> cap, Array<double> center,
                    Array<double> scale, Array<double> rad, Array<double> height,
                    double mid, double slope, double lip, double slot) {
    if(unit.ndim()!=2 || unit.shape(1)!=3 || cap.size()!=unit.size() ||
       center.ndim()!=2 || center.shape(1)!=3 || scale.size()!=center.size() ||
       rad.size()!=center.shape(0) || height.size()!=rad.size())
        throw std::invalid_argument("optical drop coordinates");
    const auto m=unit.shape(0),n=center.shape(0);
    py::array_t<float> points({m*n,ssize_t(3)}), normal({m*n,ssize_t(3)});
    auto *xyz=points.mutable_data(), *out=normal.mutable_data();
    const auto *u=unit.data(), *c=cap.data(), *origin=center.data(), *size=scale.data();
    const auto *r=rad.data(),*h=height.data();
    {
        py::gil_scoped_release unlock;
        for(ssize_t i=0;i<n;i++){
            V at=vec(origin+3*i), extent=vec(size+3*i);
            for(ssize_t j=0;j<m;j++){
                V v=vec(u+3*j),p{},z{};
                if(r[i]>0){
                    V w=vec(c+3*j);
                    p[0]=at[0]+r[i]*w[0];p[1]=at[1]+r[i]*w[1];
                    p[2]=lip+slope*(std::abs(p[0]-mid)-slot)+h[i]*w[2];
                    double gx=p[0]==mid?0.:p[0]>mid?slope:-slope;
                    double k=2*(h[i]/r[i]);
                    z=v[2]>=0.?V{k*w[0]-gx,k*w[1],1.}:V{gx,0.,-1.};
                }else{
                    for(int d=0;d<3;d++){
                        p[d]=at[d]+v[d]*extent[d];z[d]=v[d]/extent[d];
                    }
                }
                z=z/max(1.e-14,norm(z));
                for(int d=0;d<3;d++){
                    xyz[3*(i*m+j)+d]=float(p[d]);out[3*(i*m+j)+d]=float(z[d]);
                }
            }
        }
    }
    return py::make_tuple(points,normal);
}
// Stable row-major pixel lists. Preserve the scalar selection and reduction
// order of np.nonzero for each rigid, thermal or liquid identity.
py::dict projected_groups(Array<unsigned int> ids,Array<float> z,
                          Array<signed char> rigid,Array<signed char> heat,Array<signed char> specials){
    if(ids.ndim()!=2 || z.size()!=ids.size() || rigid.size()!=heat.size() || heat.size()!=specials.size())
        throw std::invalid_argument("incompatible native registration planes");
    const unsigned int *mask=ids.data();
    const float *depth=z.data();
    const signed char *r=rigid.data(),*t=heat.data(),*x=specials.data();
    const unsigned int n=rigid.size();
    const int cols=ids.shape(1);
    std::array<std::vector<int>,96> indices;
    for(int i=0;i<ids.size();++i){
        unsigned int k=mask[i];
        if(k>=n || !std::isfinite(depth[i]))continue;
        if(r[k])indices.at(r[k]).push_back(i);
        if(t[k])indices.at(t[k]+32).push_back(i);
        if(x[k])indices.at(x[k]+64).push_back(i);
    }
    py::dict groups;
    for(int i=0;i<96;++i){
        auto& rows=indices[i];
        if(rows.empty())continue;
        py::array_t<ssize_t> v(rows.size()),u(rows.size());
        auto *a=v.mutable_data(),*b=u.mutable_data();
        for(size_t j=0;j<rows.size();++j){
            a[j]=rows[j]/cols;
            b[j]=rows[j]%cols;
        }
        groups[py::int_(i)]=py::make_tuple(v,u);
    }
    return groups;
}
PYBIND11_MODULE(_wash,m){
    m.def("projected_groups",&projected_groups);
    py::class_<OpticalIndex>(m,"OpticalIndex")
        .def(py::init<Array<float>,Array<int>,Array<int>>()).def("query",&OpticalIndex::query);
    m.def("extent",&extent);
    m.def("jet_drops",&jet_drops);
    m.def("inner_side",&inner_side);
    m.def("ordered_transfer",&ordered_transfer);
    m.def("radiate",&radiate);
    m.def("nearest",&nearest);
    m.def("clearance",&clearance);
    py::class_<Sections>(m,"Sections").def(py::init<>()).def("add",&Sections::add);
    py::class_<Arm>(m,"Arm").def(py::init<py::object>()).def("fetch",&Arm::fetch)
        .def("first",[](const Arm& arm,V p,V v,V a,double t,double r)->py::object{
            Hit h=arm.first(p,v,a,t,r);
            if(!h.hit)return py::none();
            return py::dict("collision"_a=h.path,"elapsed"_a=h.elapsed,"normal"_a=h.normal,
                 "position"_a=h.point,"gap"_a=h.gap,"surface_v"_a=h.surface_v);
        });
    py::class_<Section>(m,"Section").def(py::init<py::object>()).def("solve",&Section::solve)
        .def("distance",[](const Section& section,V p){
            V n{};double d=section.sample(p,n);return py::make_tuple(d,array(n));
        });
    m.def("advance",&advance);
}
