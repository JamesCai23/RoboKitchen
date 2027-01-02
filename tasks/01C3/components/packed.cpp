// CPython public sequence, attribute, dictionary and typed-buffer APIs only.
// SDK vectors are borrowed during this callback, never read after return.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <new>
#include <vector>
namespace {
struct Failure {};
void ensure(bool ok) {
    if(!ok){if(!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError,"01C3 invalid contact input"); throw Failure{};}
}
struct Obj {
    PyObject *p;
    explicit Obj(PyObject *v):p(v){ensure(v);}
    Obj(const Obj&)=delete;
    ~Obj(){Py_XDECREF(p);}
    operator PyObject*()const{return p;}
    PyObject *release(){PyObject *q=p;p=nullptr;return q;}
};
PyObject* item(PyObject* x,int n){PyObject* v=PyTuple_GetItem(x,n);ensure(v);return v;}
long integer(PyObject*x){long v=PyLong_AsLong(x);ensure(!PyErr_Occurred());return v;}
double number(PyObject*x){double v=PyFloat_AsDouble(x);ensure(!PyErr_Occurred());return v;}
struct Field {
    Obj name;
    explicit Field(const char* s):name(PyUnicode_FromString(s)){}
    PyObject *get(PyObject*x){return PyObject_GetAttr(x,name);}
    long index(PyObject*x){Obj q(get(x));return integer(q);}
    double value(PyObject*x){Obj q(get(x));return number(q);}
};
struct Vector {
    Field X{"x"},Y{"y"},Z{"z"},state{"__getstate__"};
    PyObject *packed;
    void xyz(PyObject* v,double *f){
        if((PyObject*)Py_TYPE(v)==packed){
            Obj q(PyObject_CallMethodNoArgs(v,state.name));
            ensure(PyTuple_Check(q.p)&&PyTuple_Size(q)==3);
            for(int i=0;i<3;i++)f[i]=number(item(q,i));
        }else{f[0]=X.value(v);f[1]=Y.value(v);f[2]=Z.value(v);}
    }
};

struct View {
    Py_buffer v{};
    explicit View(PyObject*x,bool skip){
        if(!skip)ensure(PyObject_GetBuffer(x,&v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT)==0);
    }
    ~View(){if(v.obj)PyBuffer_Release(&v);}
};
struct Range {long n,start,group;PyObject* desc;};
struct Hit { double v[12]; };
PyObject *collect(PyObject*,PyObject*args)try{
    PyObject *headers,*data,*pairs,*resolve,*hits,*touch,*packed,*plan=Py_None;
    int pending;
    if(!PyArg_ParseTuple(args,"OOOOOOOp|O",&headers,&data,&pairs,&resolve,&hits,&touch,&packed,&pending,&plan))return nullptr;
    Field size("num_contact_data"),offs("contact_data_offset"),actor0("actor0"),actor1("actor1");
    Field impulse("impulse"),point("position"),norm("normal");
    Vector vec;vec.packed=packed;
    Obj iter(PyObject_GetIter(headers));
    std::vector<Hit> result;
    result.reserve(224);
    Py_ssize_t available=PyObject_Length(data);
    ensure(available>=0);
    bool direct=plan==Py_None;
    PyObject *mapping=direct?Py_None:item(plan,0);
    View mask(direct?Py_None:item(plan,1),direct),counts(direct?Py_None:item(plan,2),direct),starts(direct?Py_None:item(plan,3),direct);
    if(!direct)ensure(mask.v.itemsize==1 && counts.v.itemsize==4 && starts.v.itemsize==4 &&
                      counts.v.len==starts.v.len && PyDict_Check(mapping));
    const auto *nz=static_cast<const unsigned char*>(mask.v.buf);
    const auto *num=static_cast<const int32_t*>(counts.v.buf);
    const auto *begin=static_cast<const int32_t*>(starts.v.buf);
    const auto groups=counts.v.len/4;
    const bool mapped=!direct && PyTuple_Size(plan)>=7;
    const bool check=mapped && item(plan,6)==Py_True;
    View position(mapped?item(plan,4):Py_None,!mapped),normalv(mapped?item(plan,5):Py_None,!mapped);
    if(mapped)ensure(position.v.itemsize==4 && normalv.v.itemsize==4 &&
       !std::strcmp(position.v.format,"f") && !std::strcmp(normalv.v.format,"f") &&
       position.v.len>=mask.v.len*12 && normalv.v.len>=mask.v.len*12);
    auto *xyzbuf=static_cast<const float*>(position.v.buf);
    auto *nbuf=static_cast<const float*>(normalv.v.buf);
    auto same=[](bool matched){if(!matched){PyErr_SetString(PyExc_ArithmeticError,"01C3 ordered tensor mismatch");throw Failure{};}};
    std::vector<int> seen(groups,0);
    std::vector<Range> spans;spans.reserve(400);
    Obj points(PyObject_GetIter(data));
    Py_ssize_t cursor=0;
    while(PyObject *next=PyIter_Next(iter)){
        Obj row(next);
        long n=size.index(row);if(!n)continue;
        const long start=offs.index(row);
        ensure(start>=0 && n>0 && n<=available-start);
        Obj i(actor0.get(row)),j(actor1.get(row)),key(PyTuple_Pack(2,i.p,j.p));
        PyObject *p=PyDict_GetItemWithError(pairs,key);
        if(!p){
            ensure(!PyErr_Occurred());
            Obj found(PyObject_CallFunctionObjArgs(resolve,i.p,j.p,nullptr));
            p=PyDict_GetItemWithError(pairs,key);ensure(p);
        }
        long index=-1;
        if(!direct){
            auto idx=PyDict_GetItemWithError(mapping,key);
            if(idx){
                index=integer(idx);ensure(index>=0 && index<groups);
                seen[index]+=n;
            }else ensure(!PyErr_Occurred());
        }
        // Multiple colliders often generate contiguous headers for one
        // actor pair. Preserve all points in order and update its host
        // dictionary entry once per run, not once per collider.
        if(!spans.empty()){
            auto &last=spans.back();
            if(last.desc==p && last.group==index && last.start+last.n==start){
                last.n+=n;
                continue;
            }
        }
        spans.push_back({n,start,index,p});
    }
    ensure(!PyErr_Occurred());
    for(long g=0;g<groups;g++){
        if(num[g]!=seen[g] || begin[g]<0 || num[g]<0 || begin[g]>mask.v.len-num[g])seen[g]=-1;
        else seen[g]=begin[g];
    }
    for(const auto &span:spans){
        const auto n=span.n,start=span.start,index=span.group;
        auto p=span.desc;
        const auto base=index<0?-1:seen[index];
        if(base>=0)seen[index]+=n;
        PyObject* pair=item(p,0);
        bool record=hits!=Py_None && pair!=Py_None;
        if(hits!=Py_None && item(p,1)!=Py_None)
            ensure(PySet_Add(touch,item(p,1))==0);
        const bool food=pending && item(p,5)==Py_True;
        if(!record && !food) continue;
        const double sign=number(item(p,4));
        PyObject* old=record?PyDict_GetItemWithError(hits,pair):nullptr;
        ensure(!PyErr_Occurred());
        double total=old?number(item(old,0)):0.;
        PyObject* where=old?item(old,1):Py_None;
        double last[3]={};
        bool replace=false;
        // A verified zero run with an existing host location cannot affect
        // forces or the representative point, but still counts as touch.
        if (base>=0 && !check && (!record || where!=Py_None)
            && !std::memchr(nz+base,1,n)) continue;
        for(long k=start;k<start+n;++k) {
            // Iterator is quicker than the overloaded vector subscript.
            // Never assume SDK header ranges are contiguous or in order.
            const long slot=base<0?-1:base+k-start;
            if(slot>=0 && !check && !nz[slot]){
                if(record && !replace && where==Py_None){
                    if(mapped)std::copy_n(xyzbuf+3*slot,3,last);
                    else {Obj first(PySequence_GetItem(data,k));Obj loc(point.get(first));vec.xyz(loc,last);}
                    replace=true;
                }
                continue;
            }
            Obj c(k==cursor?PyIter_Next(points):PySequence_GetItem(data,k));
            if(k==cursor)++cursor;
            Obj raw(impulse.get(c));
            double f[3],xyz[3];
            vec.xyz(raw,f);
            if(slot>=0){
                const bool positive=f[0]||f[1]||f[2];
                same(positive==bool(nz[slot]));
                if(mapped && positive){
                    const float *normal=nbuf+3*slot;
                    const double mag=std::sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]);
                    const double projected=normal[0]*f[0]+normal[1]*f[1]+normal[2]*f[2];
                    same(std::abs(projected-mag)<=mag*2e-6);
                }
            }
            const bool used=food && (f[0]||f[1]||f[2]);
            bool changed=false;
            if(record){
                const double g=std::sqrt(f[0]*f[0]+f[1]*f[1]+f[2]*f[2]);
                changed=g>total || (!replace && where==Py_None);
                total+=g;
            }
            if(used || changed){
                if(mapped && slot>=0 && !check)std::copy_n(xyzbuf+3*slot,3,xyz);
                else {
                    Obj q(point.get(c));vec.xyz(q,xyz);
                    if(slot>=0 && check)for(int i=0;i<3;i++)same(xyzbuf[3*slot+i]==xyz[i]);
                }
                if(changed){std::copy_n(xyz,3,last);replace=true;}
                if(used) {
                    double a[3];
                    if(mapped && slot>=0 && !check)std::copy_n(nbuf+3*slot,3,a);
                    else {
                        Obj normal(norm.get(c));vec.xyz(normal,a);
                        if(slot>=0 && check)for(int i=0;i<3;i++)same(nbuf[3*slot+i]==a[i]);
                    }
                    Hit dest;
                    dest.v[0]=integer(item(p,6));dest.v[1]=integer(item(p,7));dest.v[2]=integer(item(p,8));
                    for(int m=0;m<3;++m){
                        dest.v[m+3]=f[m]*sign;dest.v[m+6]=xyz[m];dest.v[m+9]=a[m]*sign;
                    }
                    result.push_back(dest);
                }
            }
        }
        if(record && (!old || replace || total!=number(item(old,0)))){
            Obj loc(replace?Py_BuildValue("(ddd)",last[0],last[1],last[2]):Py_NewRef(where));
            Obj value(Py_BuildValue("(dO)",total,loc.p));
            ensure(PyDict_SetItem(hits,pair,value)==0);
        }
    }
    ensure(!PyErr_Occurred());
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(Hit));
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

struct Buffer{
    Py_buffer v{};
    Buffer(PyObject*x,bool write=false){
        ensure(PyObject_GetBuffer(x,&v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|(write?PyBUF_WRITABLE:0))==0);
    }
    ~Buffer(){PyBuffer_Release(&v);}
    double* data(Py_ssize_t size)const{
        ensure(v.len==size*8 && v.itemsize==8 && v.format && !std::strcmp(v.format,"d"));
        return static_cast<double*>(v.buf);
    }
};
PyObject* fold(PyObject*,PyObject*args)try{
    PyObject *samples,*rules,*loads,*fork,*make,*pick;
    double assist,work,period;
    if(!PyArg_ParseTuple(args,"OOOOOOddd",&samples,&rules,&loads,&fork,&make,&pick,&assist,&work,&period))return nullptr;
    Buffer buf(samples),f(fork,true);
    const Py_ssize_t count=buf.v.len/(8*24);
    double* in=buf.data(count*24);
    double* z=f.data(14);
    // The order across substeps and repeated pairs is physically significant.
    for(Py_ssize_t i=0;i<count;i++,in+=24) {
        const double jn=in[0];
        if(jn<=1e-12)continue;
        PyObject* meta=PyList_GetItem(rules,(Py_ssize_t)in[1]);ensure(meta);
        int flags=integer(item(meta,0)),animal=integer(item(meta,1));
        int face=(flags&1) && in[2]>0;
        bool lip=false;
        if(flags&2){
            Obj test(PyObject_CallFunction(pick,"nn",i,(Py_ssize_t)in[1]));
            int yes=PyObject_IsTrue(test);ensure(yes>=0);lip=yes;
        }
        if(flags&4){ensure(animal>=0&&animal<14);z[animal]+=in[5]/period;}
        if(flags&8)assist+=jn/period;
        if(flags&16)work+=std::max(0.,in[17]);
        PyObject* key=item(meta,4+face+2*int(lip));
        PyObject* load=PyDict_GetItemWithError(loads,key);
        bool fresh=load==nullptr;
        if(fresh){
            ensure(!PyErr_Occurred());
            Obj newrow(PyObject_CallNoArgs(make));
            ensure(PyDict_SetItem(loads,key,newrow)==0);load=newrow;
        }
        Buffer arr(load,true);
        double* row=arr.data(15);
        if(fresh){
            row[10]=in[18];
            std::copy_n(in+9,3,row+12);
        }
        row[0]+=jn;
        for(int k=0;k<3;k++){
            row[1+k]+=in[6+k]*jn;
            row[4+k]+=in[9+k]*jn;
        }
        const double tangential=std::sqrt(std::max(0.,in[3]*in[3]+in[4]*in[4]+in[5]*in[5]-jn*jn));
        // Match Python float.__pow__ on the selected platform, including
        // last-bit differences between pow(v,2) and a rounded product.
        const double slip=std::sqrt(std::max(0.,in[13]-std::pow(in[12],2.)));
        const double jf=(tangential<1e-6*jn && slip>.0006)?
            number(item(meta,lip?3:2))*jn*std::min(1.,slip/.012):tangential;
        row[7]+=jf;row[8]+=jn*slip;row[9]+=jn*std::max(0.,in[12]);row[11]+=in[5];
    }
    return Py_BuildValue("(dd)",assist,work);
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}


// Use exactly the original double operation order. The z component of the
// local point and vein distance are still evaluated by NumPy in compact.py.
inline double dot648(const double *a,const double *b){
    return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
}
inline void point648(long i,const double* xyz,const double *pos,const double *vel,
                     const double* omega,double* out){
    if(i<0){out[0]=out[1]=out[2]=0.;return;}
    const auto p=pos+i*3,v=vel+i*3,w=omega+i*3;
    const double dx=xyz[0]-p[0],dy=xyz[1]-p[1],dz=xyz[2]-p[2];
    out[0]=v[0]+(w[1]*dz-w[2]*dy);
    out[1]=v[1]+(w[2]*dx-w[0]*dz);
    out[2]=v[2]+(w[0]*dy-w[1]*dx);
}
PyObject* project648(PyObject*,PyObject*args)try{
    PyObject *rows,*pos,*vel,*omega,*out;
    double step;
    if(!PyArg_ParseTuple(args,"OOOOOd",&rows,&pos,&vel,&omega,&out,&step))return nullptr;
    Buffer src(rows),p(pos),v(vel),w(omega),dst(out,true);
    const auto count=src.v.len/(8*12),n=p.v.len/(8*3);
    const double *r=src.data(count*12),*u=p.data(n*3),*speed=v.data(n*3),*spin=w.data(n*3);
    double *y=dst.data(count*24);
    for (Py_ssize_t q=0;q<count;q++,r+=12,y+=24){
        const auto a=static_cast<long>(r[1]),b=static_cast<long>(r[2]);
        ensure(-1<=a && a<n && -1<=b && b<n);
        const auto J=r+3,x=r+6,dir=r+9;
        const double mag=std::sqrt(dot648(dir,dir));
        ensure(mag>=.5 && std::isfinite(mag));
        double normal[3],tool[3],obj[3],rel[3];
        for(int k=0;k<3;++k)normal[k]=dir[k]/mag;
        const double jn=dot648(normal,J);
        point648(a,x,u,speed,spin,tool);
        point648(b,x,u,speed,spin,obj);
        y[0]=std::abs(jn);y[1]=r[0];
        for(int k=0;k<3;++k){
            if(jn<0)normal[k]*=-1.;
            y[k+3]=J[k];y[k+6]=x[k];y[k+9]=normal[k];
            rel[k]=tool[k]-obj[k];
        }
        y[12]=dot648(rel,normal);
        y[13]=dot648(rel,rel);
        y[17]=dot648(tool,J);y[18]=step;
    }
    Py_RETURN_NONE;
}catch(const Failure&){return nullptr;}catch(const std::bad_alloc&){return PyErr_NoMemory();}

PyMethodDef methods[]={
    {"project648",project648,METH_VARARGS,nullptr},
    {"collect",collect,METH_VARARGS,nullptr},{"fold",fold,METH_VARARGS,nullptr},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_packed646",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__packed646(){return PyModule_Create(&module);}
