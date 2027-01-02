// Sewn cotton walls. XPBD in SI units, with opposite impulses on the native boundaries.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
constexpr int cols=11, rows=6, nodes=cols*rows, foods=12, bodies_count=18;
constexpr int produce=10;
using V=std::array<double,3>;
V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
V add(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
V scale(V a,double s){return {a[0]*s,a[1]*s,a[2]*s};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V at(const double* p,int i){return {p[3*i],p[3*i+1],p[3*i+2]};}
void store(double* p,int i,V a){for(int j=0;j<3;j++)p[3*i+j]=a[j];}
void accumulate(double* p,int i,V a){for(int j=0;j<3;j++)p[3*i+j]+=a[j];}
struct Edge{int a,b;double length,compliance,lambda;};
struct Panel {
    std::array<V,nodes> x,old,vel;
    // Impulses from the closing (post-fetch) contact projection are
    // exchanged with the native actors at the very next force boundary.
    std::array<V,nodes> seam_J{};
    std::array<V,produce> food_J{}, torque_J{};
    std::array<double,nodes> inv,mass;
    std::vector<Edge> edges;
    explicit Panel(const double* initial,const int* anchor,const double* nodal_mass) {
        for(int i=0;i<nodes;i++) {
            x[i]=old[i]=at(initial,i);vel[i]={0,0,0};
            mass[i]=nodal_mass[i];
            inv[i]=anchor[i]>=0?0.:1./mass[i];
        }
        for(int r=0;r<rows;r++)for(int c=0;c<cols;c++){
            int a=r*cols+c;
            auto stitch=[&](int b,double compliance){
                V d=sub(x[a],x[b]);
                // Extra material in the two end darts above the book hinge.
                // Only the first row crosses the two moving floor inserts.
                double dart = r==0 && a%cols<=5 && b%cols>5 &&
                              std::abs(x[0][0]-x[cols-1][0])<.001 ? .014 : 0.;
                edges.push_back({a,b,std::sqrt(dot(d,d))+dart,compliance,0});
            };
            if(c+1<cols)stitch(a+1,.00065);
            if(r+1<rows)stitch(a+cols,.00060);
            if(r+1<rows&&c+1<cols){stitch(a+cols+1,.0033);}
            if(r+1<rows&&c>0){stitch(a+cols-1,.0033);}
            if(c+2<cols)stitch(a+2,.040);
            if(r+2<rows)stitch(a+2*cols,.040);
        }
    }
};

// Closest point to the origin on a triangle in unit ellipsoid coordinates.
// Interior, edges and corners are all possible contact sites.
V closest(V a,V b,V c) {
    V u=sub(b,a),v=sub(c,a);
    double uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),au=dot(a,u),av=dot(a,v);
    double det=uu*vv-uv*uv;
    if(det>1.e-16){
        double s=(av*uv-au*vv)/det,t=(au*uv-av*uu)/det;
        if(s>=0. && t>=0. && s+t<=1.)return {1.-s-t,s,t};
    }
    V pts[3]={a,b,c},w{};
    double best=1.e30;
    for(int j=0;j<3;j++){
        int k=(j+1)%3;
        V d=sub(pts[k],pts[j]);
        double t=std::clamp(-dot(pts[j],d)/std::max(dot(d,d),1.e-20),0.,1.);
        V q=add(pts[j],scale(d,t));
        if(dot(q,q)<best){best=dot(q,q);w={};w[j]=1.-t;w[k]=t;}
    }
    return w;
}

// This uses the same diagonal, attachments and vertex masses as the sewn
// mesh. Each envelope encloses every vertex of one measured grocery surface.
// The extra 0.8 mm represents the distance to the woven mid-surface.
constexpr double cover=.0008;
void faces(Panel& p,const double* bodies,double h,double dt,double* anchors,
           double* force,double* moment,double* metrics,double* gap=nullptr){
    // Reject a whole panel only when every triangle would fail the same
    // axis test below. Earlier contacts can move nodes within this sweep.
    V lo=p.x[0],hi=lo;
    auto enclose=[&](const V& x) {
        for(int a=0;a<3;a++){
            lo[a]=std::min(lo[a],x[a]);hi[a]=std::max(hi[a],x[a]);
        }
    };
    for(const auto& x:p.x)enclose(x);
    for(int k=0;k<produce;k++){
        const double* b=bodies+15*k;
        V center={b[0],b[1],b[2]};
        double rmin=std::min({b[12],b[13],b[14]}),rmax=std::max({b[12],b[13],b[14]});
        double bound=1.+cover/rmin;
        double reach=rmax*bound+(gap?.030:.00001);
        if(lo[0]>center[0]+reach || hi[0]<center[0]-reach ||
           lo[1]>center[1]+reach || hi[1]<center[1]-reach ||
           lo[2]>center[2]+reach || hi[2]<center[2]-reach)continue;
        auto triangle=[&](int i,int j,int l){
            int ids[3]={i,j,l};
            for(int a=0;a<3;a++){
                if(std::min({p.x[i][a],p.x[j][a],p.x[l][a]})>center[a]+reach ||
                   std::max({p.x[i][a],p.x[j][a],p.x[l][a]})<center[a]-reach)return;
            }
            V q[3]{};
            for(int m=0;m<3;m++){
                V rel=sub(p.x[ids[m]],center);
                for(int a=0;a<3;a++){
                    for(int t=0;t<3;t++)q[m][a]+=b[3+3*t+a]*rel[t];
                    q[m][a]/=b[12+a];
                }
            }
            V w=closest(q[0],q[1],q[2]);
            V point=add(add(scale(q[0],w[0]),scale(q[1],w[1])),scale(q[2],w[2]));
            double distance=std::sqrt(dot(point,point));
            if(gap){
                gap[k]=std::min(gap[k],(distance-1.)*(distance<1.?rmax:rmin));
                return;
            }
            if(distance>=bound || distance<1.e-10)return;
            V n{};
            for(int a=0;a<3;a++)for(int t=0;t<3;t++)
                n[t]+=b[3+3*t+a]*point[a]/b[12+a];
            double length=std::sqrt(dot(n,n));
            n=scale(n,1./length);
            double depth=(bound-distance)*distance/length;
            double mobility=0.,peak=0.;
            V arm{};
            for(int m=0;m<3;m++){
                double f=w[m]*p.inv[ids[m]];
                mobility+=f*w[m];peak=std::max(peak,f);
                arm=add(arm,scale(sub(p.x[ids[m]],center),w[m]));
            }
            // The fixed tapes and floor edges already have native contact.
            if(peak<1.e-7)return;
            double lambda=std::min(depth/(mobility+1./(k<6?.056:.096)),.003/peak);
            lambda=std::min(lambda,1.5*h*h);
            V J=scale(n,lambda/h);
            for(int m=0;m<3;m++){
                int id=ids[m];
                if(p.inv[id]){
                    p.x[id]=add(p.x[id],scale(J,h*w[m]*p.inv[id]));
                    enclose(p.x[id]);
                }
                else if(anchors)accumulate(anchors,id,scale(J,w[m]/dt));
                else p.seam_J[id]=add(p.seam_J[id],scale(J,w[m]));
            }
            V R=scale(J,-1.);
            V M={arm[1]*R[2]-arm[2]*R[1],arm[2]*R[0]-arm[0]*R[2],arm[0]*R[1]-arm[1]*R[0]};
            if(force){
                accumulate(force,k,scale(R,1./dt));accumulate(moment,k,scale(M,1./dt));
            }else{
                p.food_J[k]=add(p.food_J[k],R);p.torque_J[k]=add(p.torque_J[k],M);
            }
            metrics[1]+=lambda/(h*dt);metrics[2]=std::max(metrics[2],depth);
            metrics[4+k]+=lambda/h;
        };
        for(int r=0;r<rows-1;r++)for(int c=0;c<cols-1;c++){
            int a=r*cols+c;
            triangle(a,a+1,a+cols+1);triangle(a,a+cols+1,a+cols);
        }
    }
}
}

extern "C" void* textile_create(const double* initial,const int* anchor,const double* nodal_mass){return new Panel(initial,anchor,nodal_mass);}
extern "C" void textile_destroy(void* p){delete static_cast<Panel*>(p);}
extern "C" void textile_step(void* raw,double dt,const double* anchors,const double* bodies,
                             const double* floors,double* xyz,double* anchor_force,double* body_force,
                             double* body_moment,double* metrics) {
    auto& p=*static_cast<Panel*>(raw);
    constexpr int sweeps=7;
    const int cycles=std::max(1,int(std::ceil(dt*120.-1e-9)));
    double h=dt/cycles;
    std::fill(anchor_force,anchor_force+nodes*3,0.);
    std::fill(body_force,body_force+bodies_count*3,0.);
    std::fill(body_moment,body_moment+bodies_count*3,0.);
    std::fill(metrics,metrics+4+produce,0.);
    for(int i=0;i<nodes;i++){
        accumulate(anchor_force,i,scale(p.seam_J[i],1./dt));p.seam_J[i]={};
    }
    for(int k=0;k<produce;k++){
        accumulate(body_force,k,scale(p.food_J[k],1./dt));p.food_J[k]={};
        accumulate(body_moment,k,scale(p.torque_J[k],1./dt));p.torque_J[k]={};
    }
    for(int substep=0;substep<cycles;substep++){
        for(auto& e:p.edges)e.lambda=0.;
        for(int i=0;i<nodes;i++){
            p.old[i]=p.x[i];
            if(p.inv[i]==0.){
                // Interpolate the boundary to the current native attachment over this interval.
                p.x[i]=add(p.x[i],scale(sub(at(anchors,i),p.x[i]),1./(cycles-substep)));
                accumulate(anchor_force,i,{0,0,-p.mass[i]*9.81/cycles});
            }else{
                p.vel[i][2]-=9.81*h;
                p.x[i]=add(p.x[i],scale(p.vel[i],h));
            }
        }
        for(int iter=0;iter<sweeps;iter++){
            for(auto& e:p.edges){
                V delta=sub(p.x[e.b],p.x[e.a]);double len=std::sqrt(dot(delta,delta));
                if(len<1e-8)continue;
                double gap=len-e.length;
                // Woven cotton buckles in compression. Chords resist tension without enforcing a flat pose.
                double alpha=e.compliance/(h*h);
                double dl=(-gap-alpha*e.lambda)/(p.inv[e.a]+p.inv[e.b]+alpha);
                double updated=std::clamp(e.lambda+dl,-1.8*h*h,0.);
                dl=updated-e.lambda;e.lambda=updated;
                V corr=scale(delta,dl/len);
                p.x[e.a]=sub(p.x[e.a],scale(corr,p.inv[e.a]));
                p.x[e.b]=add(p.x[e.b],scale(corr,p.inv[e.b]));
                if(p.inv[e.a]==0.) accumulate(anchor_force,e.a,scale(corr,-1./(h*h*cycles)));
                if(p.inv[e.b]==0.) accumulate(anchor_force,e.b,scale(corr,1./(h*h*cycles)));
                if(iter==sweeps-1)metrics[0]=std::max(metrics[0],gap/e.length);
            }
            for(int i=0;i<nodes;i++){
                if(!p.inv[i])continue;
                // Actual native table and storage floor plane within the task's working region.
                double tx=p.x[i][0]-1.12,ty=p.x[i][1]+2.42;
                double floor=tx*tx+ty*ty<.560*.560&&p.old[i][2]>.724?.750:0.;
                for(int f=0;f<2;f++){
                    const double* b=floors+8*f;
                    if(std::abs(p.x[i][0]-b[0])<b[2]&&std::abs(p.x[i][1]-b[1])<b[3])floor=std::max(floor,b[4]);
                    for(int axis=0;axis<2;axis++)for(int sign:{-1,1}){
                        int other=1-axis;
                        if(std::abs(p.x[i][other]-b[other])>b[2+other]+.0045)continue;
                        double top=axis==1&&sign<0?b[6]:b[5];
                        if(p.x[i][2]>=top+.0007||p.x[i][2]<b[4]-.012)continue;
                        double center=b[axis]+sign*b[2+axis],delta=p.x[i][axis]-center;
                        double penetration=b[7]+.0007-std::abs(delta);
                        if(penetration<=0)continue;
                        if(top+.0007-p.x[i][2]<penetration)p.x[i][2]=top+.0007;
                        else p.x[i][axis]=center+std::copysign(b[7]+.0007,p.old[i][axis]-center);
                    }
                }
                if(p.x[i][2]<floor+.0007)p.x[i][2]=floor+.0007;
                for(int k=produce;k<bodies_count;k++){
                    const double* b=bodies+15*k;
                    V origin={b[0],b[1],b[2]};
                    V rel=sub(p.x[i],origin);
                    if(dot(rel,rel)>(k<foods?.0196:.039))continue;
                    V local{},grad{};
                    for(int j=0;j<3;j++)for(int t=0;t<3;t++)local[j]+=b[3+3*t+j]*rel[t];
                    double depth=0.;
                    if(k<foods){
                        double d2=0.;
                        for(int j=0;j<3;j++){double r=b[12+j];d2+=local[j]*local[j]/(r*r);grad[j]=local[j]/(r*r);}
                        if(d2>=1.||d2<1e-8)continue;
                        double g=std::sqrt(dot(grad,grad));
                        depth=(1.-std::sqrt(d2))*std::sqrt(d2)/g;
                        grad=scale(grad,1./g);
                    }else{
                        V clearance={b[12]+.0007-std::abs(local[0]),b[13]+.0007-std::abs(local[1]),b[14]+.0007-std::abs(local[2])};
                        int axis=std::min_element(clearance.begin(),clearance.end())-clearance.begin();
                        depth=clearance[axis];
                        if(depth<=0)continue;
                        grad[axis]=std::copysign(1.,local[axis]);
                    }
                    V normal{};
                    for(int j=0;j<3;j++)for(int t=0;t<3;t++)normal[t]+=b[3+3*t+j]*grad[j];
                    double corr=std::min(.004,depth);p.x[i]=add(p.x[i],scale(normal,corr));
                    V force=scale(normal,-p.mass[i]*corr/(h*h*cycles));
                    accumulate(body_force,k,force);
                    accumulate(body_moment,k,{rel[1]*force[2]-rel[2]*force[1],rel[2]*force[0]-rel[0]*force[2],rel[0]*force[1]-rel[1]*force[0]});
                    metrics[1]+=std::sqrt(dot(force,force));metrics[2]=std::max(metrics[2],depth);
                }
            }
            faces(p,bodies,h,dt,anchor_force,body_force,body_moment,metrics);
        }
        for(int i=0;i<nodes;i++){
            V observed=scale(sub(p.x[i],p.old[i]),1./h);
            metrics[3]=std::max(metrics[3],std::sqrt(dot(observed,observed)));
            // Dampen sub-grid wrinkles and sliding against the table and drawer.
            double friction=p.x[i][2]<=.75071 || (std::abs(p.x[i][0]-floors[0])<floors[2]
                  && std::abs(p.x[i][1]-floors[1])<floors[3] && p.x[i][2]<=floors[4]+.00071)?65.:0.;
            p.vel[i]=scale(observed,std::exp(-(8.5+friction)*h));
            store(xyz,i,p.x[i]);
        }
    }
}

// Resolve residual normal motion between the two solvers without advancing
// either clock. Correct the dynamical state, including velocity and reaction.
// dt=0 measures the unadvanced reset without changing the sewn rest shape.
extern "C" void textile_fetch(void* raw,double dt,const double* bodies,double* xyz,
                              double* metrics,double* gap){
    auto& p=*static_cast<Panel*>(raw);
    if(dt>0.){
        auto start=p.x;
        for(int i=0;i<4;i++)faces(p,bodies,dt,dt,nullptr,nullptr,nullptr,metrics);
        for(int i=0;i<nodes;i++){
            p.vel[i]=add(p.vel[i],scale(sub(p.x[i],start[i]),1./dt));
            metrics[3]=std::max(metrics[3],std::sqrt(dot(p.vel[i],p.vel[i])));
            store(xyz,i,p.x[i]);
        }
    }
    std::fill(gap,gap+produce,.030);
    faces(p,bodies,dt,dt,nullptr,nullptr,nullptr,metrics,gap);
}
