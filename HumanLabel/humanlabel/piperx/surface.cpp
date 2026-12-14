// Orthographic display of AgileX triangle meshes and authored per-corner normals.
// The motion and collision model remain in MuJoCo.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
using namespace std;
struct RGB{uint8_t r,g,b;};
struct Vec{float x,y,z;};
struct Vertex{Vec p,n,k;};
static Vec add(Vec a,Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static Vec mul(Vec a,float x){return {a.x*x,a.y*x,a.z*x};}
static Vec rot(const float* m,Vec a){return {m[0]*a.x+m[1]*a.y+m[2]*a.z,m[4]*a.x+m[5]*a.y+m[6]*a.z,m[8]*a.x+m[9]*a.y+m[10]*a.z};}
static float dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static float sat(float a){return clamp(a,0.f,1.f);}
static float sq(float x){return x*x;}
static float pow8(float v){return sq(sq(sq(sat(v))));}
static uint8_t channelByte(float x){return (uint8_t)clamp(x+.5f,0.f,255.f);}
static RGB light(Vec n,Vec k){
 n=mul(n,1.f/sqrtf(max(dot(n,n),1.e-18f)));
 if(n.z>0)n=mul(n,-1.f);
 Vec v=add(mul(n,-2*n.z),{0.f,0.f,-1.f});
 float key=sat(dot(n,{-.47f,-.72f,-.51f})), fill=sat(dot(n,{.81f,-.28f,-.51f}));
 float rim=pow8(dot(n,{.72f,-.69f,.05f}));
 float edge=sq(1.f+n.z);
 // Broad softbox, two long strip highlights, and a low-contrast fill.
 float box=pow8(dot(v,{-.48f,-.77f,-.42f}));
 float strip=sq(pow8(dot(v,{.84f,-.48f,.25f})));
 float strip2=sq(pow8(dot(v,{-.97f,.10f,.20f})));
 float metal=(k.x>66.f && k.z>58.f && k.x<225.f)?1.f:0.f;
 float sheen=(.65f+.43f*metal)*(13.f*key*key+37.f*box+47.f*strip+32.f*strip2+26.f*rim+28.f*edge);
 float d=.54f+.54f*key+.24f*fill-.09f*n.y;
 float ambient=3.f+2.f*edge;
 return {channelByte(d*k.x+sheen*.96f+ambient),channelByte(d*k.y+sheen+ambient),channelByte(d*k.z+sheen*1.045f+ambient*1.12f)};
}
extern "C" void draw(int W,int H,const RGB* bg,RGB* result,int count,const int *spans,const Vertex* vertices,const float* transform){
 const int w=W*2,h=H*2;
 static thread_local vector<float> z;
 static thread_local vector<RGB> screen;
 z.assign(w*h,1e8f);screen.resize(w*h);
 for(int i=0;i<count;i++){
  const float* M=transform+i*12;
  const Vertex *base=vertices+spans[2*i];
  Vec shift={M[3],M[7],M[11]};
  for(int j=0;j<spans[2*i+1];j+=3){
    const Vertex *f=base+j;
    Vec a=add(rot(M,f[0].p),shift),b=add(rot(M,f[1].p),shift),c=add(rot(M,f[2].p),shift);
    Vec u={b.x-a.x,b.y-a.y,b.z-a.z},v={c.x-a.x,c.y-a.y,c.z-a.z};
    float det=u.x*v.y-u.y*v.x;
    if(det>=-1.e-5f)continue;
    int l=max(0,(int)ceilf(min({a.x,b.x,c.x}))),r=min(w-1,(int)floorf(max({a.x,b.x,c.x})));
    if(l>r)continue;
    int t=max(0,(int)ceilf(min({a.y,b.y,c.y}))),end=min(h-1,(int)floorf(max({a.y,b.y,c.y})));
    if(t>end)continue;
    float inv=1.f/det;
    for(int y=t;y<=end;y++)for(int x=l;x<=r;x++){
       float s=((x-a.x)*v.y-(y-a.y)*v.x)*inv;
       float p=(u.x*(y-a.y)-u.y*(x-a.x))*inv;
       if(s<-1.e-5f||p<-1.e-5f||p+s>1.00001f)continue;
       int idx=y*w+x;
       float d=a.z+s*u.z+p*v.z;if(d>=z[idx])continue;
       z[idx]=d;
       Vec n=add(mul(f[0].n,1.f-s-p),add(mul(f[1].n,s),mul(f[2].n,p)));
       screen[idx]=light(rot(M,n),f[0].k);
    }
  }
 }
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    int i=y*W+x,j=2*y*w+2*x;
    auto get=[&](int k){return z[k]==1e8f?bg[i]:screen[k];};
    RGB a=get(j),b=get(j+1),c=get(j+w),d=get(j+w+1);
    result[i]={(uint8_t)((a.r+b.r+c.r+d.r+2)>>2),(uint8_t)((a.g+b.g+c.g+d.g+2)>>2),(uint8_t)((a.b+b.b+c.b+d.b+2)>>2)};
 }
}
