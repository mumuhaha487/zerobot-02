// Single-thread, event/window hybrid simulator. Build via a2_run.py.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using U = uint64_t;
constexpr int H=240, TRAIN=128, TEST=32, N=11, WIDTH=24;
constexpr int SHIFT=37*N;
constexpr double HI=.82, LO=.18;
const char* names[]={"full","short","misaligned","stabilizer","scalar","ctrnn"};
U mix(U x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double u01(U x){return (mix(x)>>11)*0x1.0p-53;}
U key(int s,int ep,int lane,int i=0){return U(s)*100000000ULL+U(ep)*100000ULL+U(lane)*100ULL+i;}
double clip(double x,double a,double b){return std::max(a,std::min(b,x));}
double logistic(double x){return 1/(1+std::exp(-x));}
constexpr int contact(int i){return 1+21*i;}
struct World {
 int side,rev,phase,a,b;
 std::array<double,N> yield,policy;
 std::array<int,N> teacher;
 World(int seed,int ep) {
   side=u01(key(seed,ep,1))<.5;rev=72+int(82*u01(key(seed,ep,2)));
   // Uniform independent global shift; one event per afferent in a 40 ms period.
   phase=side^(int(mix(seed)%2));a=int(u01(key(seed,ep,3))*40);b=(a+20*phase)%40;
   for(int i=0;i<N;i++){yield[i]=u01(key(seed,ep,4,i));policy[i]=u01(key(seed,ep,5,i));teacher[i]=u01(key(seed,ep,6,i))<.5;}
 }
 int rich(int i) const{return side^(contact(i)>=rev);}
 int food(int i,int act) const{return yield[i]<(act==rich(i)?HI:LO);}
};
struct Params {float w[2][WIDTH],scale[2],inh[2];};
static_assert(sizeof(Params)==52*sizeof(float),"parameter budget");
Params start(int seed){Params p{};for(int a=0;a<2;a++){p.scale[a]=1;p.inh[a]=.1f;for(int j=0;j<WIDTH;j++)p.w[a][j]=float(.51+.045*(u01(key(seed,0,70+a,j))-.5));}return p;}
U hash(const void* obj,size_t n){U h=1469598103934665603ULL;auto p=(const unsigned char*)obj;for(size_t i=0;i<n;i++)h=(h^p[i])*1099511628211ULL;return h;}
struct Tape {
 std::vector<float>d;double critic=0,ac1=0;int high=0;
 Tape(int seed){
   for(int ep=0;ep<TRAIN;ep++){World w(seed,ep);for(int i=0;i<N;i++){int v=w.food(i,w.teacher[i]);d.push_back(float(v));high+=v;}}
   critic=double(high)/d.size();for(float &v:d)v-=float(critic);
   for(size_t i=0;i<d.size();i++)ac1+=d[i]*d[(i+1)%d.size()];
 }
 float td(int arm,int ep,int i)const{return d[(ep*N+i+(arm==2?SHIFT:0))%d.size()];}
};
// Environment-owned pending transaction. No accessor exposes its future payoff.
struct Ledger {
 int index=-1,side=-1,due=-1;
 void offer(int i,int a,int k,int lag){if(index!=-1)throw std::runtime_error("overlap");index=i;side=a;due=k+lag;}
 int settle(int k,const World&w){if(index<0||k!=due)return -1;int f=w.food(index,side);index=-1;side=-1;due=-1;return f;}
};
struct Metrics{
 long long hvs=0,win=0,alive=0,hit=0,post=0,miss=0,allhit=0,opp=0,food=0,burst=0,silent=0,nw=0,spike=0,bound=0,boundden=0;
 long long prehit=0,pren=0,firsthit=0,firstn=0,ordinary=0,special=0,maxwork=0,postmiss=0,postn=0;
 double energy=0,toxin=0,sumprob=0;U world=0,public_o=0;
};
struct Body {
 Params &p;int arm;double gain;bool train,cont,scalar;
 // x: gated recurrent firing state; v: cell voltage/rate; echo: somatic action latch.
 float x[WIDTH]{},v[48]{},echo[2]{},rate[2]{},e[2][WIDTH]{};
 int last_post[2]{-100000,-100000},last_time=0;int64_t op=0,spec=0;
 Body(Params& pp,int a,double g,bool tr):p(pp),arm(a),gain(g),train(tr),cont(a==5),scalar(a==4){}
 int emit(int j,float drive){
   // Non-leaky integrator with hard reset; within a window constant drive has exact spike count.
   v[j]+=drive;int n=int(v[j]);v[j]-=float(n);return n;
 }
 void latch(const float gate[6]){
   for(int j=0;j<WIDTH;j++)x[j]=cont ? .012f*x[j]+.988f*gate[j/4]:gate[j/4];
   op+=cont?72:24;
 }
 int cue(int tA,int tB){
   if(scalar)return 0;
   int dt=std::abs(tA-tB),n=0;float coincidence=0;
   // First afferent raises the membrane; only relative inter-event decay is used.
   for(int m=0;m<4;m++){
     double vm=1+std::exp(-double(dt)/(3.5+.3*m));float th=float(1.56+.035*m);
     if(cont){v[40+m]=float(logistic(15*(vm-th)));coincidence+=v[40+m]*.25f;}
     else{v[40+m]=float(vm);if(v[40+m]>=th){n++;v[40+m]=0;coincidence+=.25f;}}
   }
   float g[6]={coincidence,1-coincidence,0,0,0,0};latch(g);spec+=cont?8:4;op+=48;return n;
 }
 void clear_echo(){echo[0]=0;echo[1]=0;}
 void feedback(int high){
   if(scalar)return;
   // Only the executed motor echo and the just-delivered resource class enter this gate.
   float g[6]={};for(int a=0;a<2;a++){g[2+2*a+high]=echo[a];}
   latch(g);clear_echo();op+=4;
 }
 int tick(float fraction){
   if(scalar)return 0;
   int n=0;float total=0;
   for(int j=0;j<WIDTH;j++){
     float drive=x[j]*(2.44f-.18f*(j%4))*fraction;
     if(cont){x[j]*=.9995f;v[j]+=.75f*(drive-v[j]);total+=v[j];}
     else{int out=emit(j,drive);n+=out;total+=drive;x[j]=float(out>0);}
   }
   int echo_spikes[2]={};
   for(int j=0;j<8;j++){
     float d=echo[j/4]*(1.9f+.08f*(j%4))*fraction;
     if(cont)v[24+j]+=.8f*(d-v[24+j]);else{int out=emit(24+j,d);n+=out;echo_spikes[j/4]+=out;}
   }
   if(!cont){for(int a=0;a<2;a++)echo[a]=float(echo_spikes[a]>0);}
   // Four common inhibitory interneurons, driven by total ensemble activity.
   for(int j=0;j<4;j++){float d=total*(.060f+.003f*j);if(cont)v[44+j]+=.8f*(d-v[44+j]);else n+=emit(44+j,d);}
   op+=cont?WIDTH*8+8*6+4*5:WIDTH*8+8*7+4*5+2;return n;
 }
 void decay(int ms){
   double k=std::exp(-double(ms-last_time)/(arm==1?20.:2000.));last_time=ms;
   for(auto &row:e)for(float &z:row)z*=float(k);
   op+=2*WIDTH;spec++;
 }
 double action(int &spikes){
   if(scalar)return .5;
   float y[2]{},inhib=0;for(int j=0;j<4;j++)inhib+=v[44+j];
   for(int a=0;a<2;a++){
     float exc=0;for(int j=0;j<WIDTH;j++)exc+=p.w[a][j]*x[j]*.25f;
     for(int m=0;m<4;m++){
       int j=32+4*a+m;float d=std::max(.03f,.78f+.23f*m+2.5f*p.scale[a]*exc-p.inh[a]*rate[1-a]-.025f*inhib);
       if(cont){v[j]=.15f*v[j]+.85f*d;y[a]+=v[j];}
       else{int s=emit(j,d);spikes+=s;y[a]+=float(s);}
     }
   }
   if(train){
     for(int a=0;a<2;a++){
       p.scale[a]=float(clip(p.scale[a]+.00028*(2.3-y[a]*.25),.85,1.15));
       p.inh[a]=float(clip(p.inh[a]+.00012*rate[1-a]*(y[a]*.25-2.3),.02,.3));
     }
     op+=28;
   }
   rate[0]=.25f*y[0];rate[1]=.25f*y[1];op+=2*WIDTH*3+8*14+14;spec++;
   return .02+.96*logistic(gain*(y[1]-y[0]));
 }
 int executed(int a,int ms){
   if(scalar)return 0;
   clear_echo();echo[a]=1;op+=3;
   int pairing=0;if(!cont){for(float drive:x)pairing+=(drive>.5f);pairing+=4;op+=WIDTH;}
   if(!train||arm==3)return pairing;
   // At the opening of the motor gate the active presynaptic ensemble supplies one
   // normalized volley. The executed motor population fires 8 ms later, at contact.
   decay(ms);
   if(cont){
     for(int j=0;j<WIDTH;j++){e[a][j]+=x[j];}op+=WIDTH;
   }else{
     for(int b=0;b<2;b++){
       float anti=float(std::exp(-double(ms-8-last_post[b])/20.));
       for(int j=0;j<WIDTH;j++)e[b][j]-=.60f*anti*x[j];
     }
     constexpr float ltp=.670320046f;
     for(int j=0;j<WIDTH;j++)e[a][j]+=ltp*x[j];
     spec+=2;op+=5*WIDTH;
   }
   last_post[a]=ms;
   return pairing;
 }
 void modulate(float delta,int ms){
   if(!train||arm==3||scalar)return;
   decay(ms);for(int a=0;a<2;a++)for(int j=0;j<WIDTH;j++)
     p.w[a][j]=float(clip(p.w[a][j]+.036*delta*e[a][j],.04,1.0));
   op+=2*WIDTH*4;
 }
};
void episode(int seed,int ep,int delay,int arm,double gain,Params &p,const Tape &t,bool tr,Metrics &m){
 World w(seed,ep);Body body(p,arm,gain,tr);Ledger ledger;int cue_sp=body.cue(w.a,w.b),ix=0;
 double E=.57,Q=.13;int nd=delay/200;long long epwork=0;
 U mapid=mix(key(seed,ep,44)+w.rev*101+w.a*301+w.b*503+w.side);
 for(int i=0;i<N;i++){mapid=mix(mapid^U(w.yield[i]*0x1.0p53));mapid=mix(mapid^U(w.policy[i]*0x1.0p53));mapid=mix(mapid^w.teacher[i]);}
 m.world^=mapid;
 // Public snapshot at each choice is always just the same two unmarked sites and GO.
 m.public_o^=mix(key(0,ep,12));
 for(int k=0;k<H;k++){
   int spikes=k==0?cue_sp:0;
   int settled_ix=ledger.index,f=ledger.settle(k,w);
   if(f>=0){
     if(f)E=std::min(.96,E+.140);else{E=std::min(.96,E+.025);Q=std::min(.96,Q+.16);}
     m.food+=f;body.modulate(tr?t.td(arm,ep,settled_ix):0,k*200);body.feedback(f);
   }
   if(ix<N && k==contact(ix)){
     double pr=body.action(spikes);int a=tr?w.teacher[ix]:w.policy[ix]<pr;
     spikes+=body.executed(a,k*200);ledger.offer(ix,a,k,nd);
     int good=(a==w.rich(ix));m.miss+=!good;m.allhit+=good;m.opp++;m.sumprob+=pr;
     if(ix==0){m.firsthit+=good;m.firstn++;}
     if(k<w.rev){m.prehit+=good;m.pren++;}
     else {m.postmiss+=!good;m.postn++;}
     if(k>=w.rev+42){m.hit+=good;m.post++;}
     ix++;
   }
   // All cue latches open when the 40 ms presentation closes, independently of phase.
   spikes+=body.tick(k==0?.8f:1.f);
   E=.155+(E-.155)*.988;Q*=.981;
   m.win++;m.alive+=(E>0 && Q<1);m.hvs+=(E>0 && Q<1 && E>=.44 && Q<=.28);m.energy+=E;m.toxin+=Q;
   if(arm<4){m.nw++;m.silent+=spikes==0;m.burst+=spikes>48*.2*20;m.spike+=spikes;}
 }
 if(ledger.index!=-1||ix!=N)throw std::runtime_error("unsettled transaction");
 m.ordinary+=body.op;m.special+=body.spec;epwork=body.op+16*body.spec;m.maxwork=std::max(m.maxwork,epwork);
}
void dump(const Metrics&m){
 std::cout<<"{\"hvs_num\":"<<m.hvs<<",\"hvs_den\":"<<m.win<<",\"alive_num\":"<<m.alive
 <<",\"hit_num\":"<<m.hit<<",\"hit_den\":"<<m.post<<",\"regret\":"<<m.miss*(HI-LO)
 <<",\"regret_suboptimal_choices\":"<<m.miss<<",\"opportunities\":"<<m.opp<<",\"all_hits\":"<<m.allhit
 <<",\"post_reversal_regret\":"<<m.postmiss*(HI-LO)<<",\"post_reversal_choices\":"<<m.postn
 <<",\"first_hit_num\":"<<m.firsthit<<",\"first_hit_den\":"<<m.firstn<<",\"pre_hit_num\":"<<m.prehit<<",\"pre_hit_den\":"<<m.pren
 <<",\"delivered_high\":"<<m.food<<",\"burst_num\":"<<m.burst<<",\"silent_num\":"<<m.silent<<",\"neural_windows\":"<<m.nw
 <<",\"spikes\":"<<m.spike<<",\"energy_mean\":"<<m.energy/m.win<<",\"toxin_mean\":"<<m.toxin/m.win
 <<",\"bound_num\":"<<m.bound<<",\"bound_den\":"<<m.boundden<<",\"p_right_mean\":"<<m.sumprob/m.opp
 <<",\"accounted_ordinary\":"<<m.ordinary<<",\"accounted_special\":"<<m.special<<",\"max_episode_work\":"<<m.maxwork
 <<",\"world_hash\":\""<<std::hex<<m.world<<"\",\"instant_observation_hash\":\""<<m.public_o<<std::dec<<"\"}";
}
void check(bool good){if(!good)throw std::runtime_error("A2 selftest failed");}
int selftest(){
 int probes=0,settles=0;double maxerr=0,acerr=0;
 for(int phase=0;phase<2;phase++)for(int shift=0;shift<40;shift++){
   for(int a:{0,5}){
     auto p=start(4000);Body b(p,a,1,false);int s=b.cue(shift,(shift+20*phase)%40);
     check((b.x[0]>.5)==(phase==0));if(!a)check(s==(phase?0:4));probes++;
   }
 }
 for(int a:{0,1}){
   auto p=start(4000);Body b(p,a,1,true);b.e[0][0]=1;b.decay(4000);
   double target=std::exp(-4000./(a==1?20.:2000.));
   if(!a)maxerr=std::abs(b.e[0][0]/target-1);
   else check(b.e[0][0]<1e-30);
 }
 check(maxerr<.01);
 for(int lag:{1,5,20}){
   World w(4000,0),other=w;w.yield[0]=0;other.yield[0]=1;
   Ledger x,y;x.offer(0,0,1,lag);y.offer(0,0,1,lag);
   for(int k=1;k<1+lag;k++)check(x.settle(k,w)==-1&&y.settle(k,other)==-1);
   check(x.settle(1+lag,w)==1&&y.settle(1+lag,other)==0);check(x.settle(2+lag,w)==-1);settles++;
 }
 Tape t(4002);std::vector<float> a=t.d,b;
 for(int j=0;j<TRAIN*N;j++)b.push_back(t.td(2,j/N,j%N));
 for(int lag:{0,1,2,11,19,127}){double l=0,r=0;for(size_t j=0;j<a.size();j++){l+=a[j]*a[(j+lag)%a.size()];r+=b[j]*b[(j+lag)%a.size()];}acerr=std::max(acerr,std::abs(l-r));}
 check(std::vector<float>(a)!=b);
 std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());check(a==b&&acerr<1e-6);
 std::cout<<"{\"phase_shift_body_probes\":"<<probes<<",\"paired_ledger_tests\":"<<settles
 <<",\"long_trace_relative_error\":"<<maxerr<<",\"td_multiset_exact\":true,\"td_circular_ac_max_error\":"<<acerr<<"}\n";return 0;
}
U thread_cycles(){
#ifdef _WIN32
 ULONG64 c=0;QueryThreadCycleTime(GetCurrentThread(),&c);return c;
#else
 return 0;
#endif
}
int main(int argc,char**argv){
 if(argc==2&&std::string(argv[1])=="--selftest")return selftest();
 if(argc!=7)return 2;
 std::string mode=argv[1],file=argv[6];int seed=std::atoi(argv[2]),d=std::atoi(argv[3]);
 double gain=std::atof(argv[4]);int only=std::atoi(argv[5]);bool tr=(mode=="train");
 if((!tr&&mode!="eval")||(d!=200&&d!=1000&&d!=4000))return 3;
 std::fstream fp(file,std::ios::binary|(tr?(std::ios::out|std::ios::trunc):std::ios::in));
 if(!fp)return 4;
 Tape t(seed);std::cout<<std::setprecision(12)<<"[";
 bool first=true;
 for(int arm=0;arm<6;arm++){
   if(only>=0 && arm!=only)continue;
   Params p=start(seed);if(!tr&&arm!=4)fp.read((char*)&p,sizeof(p));if(!fp)return 5;
   U initial=arm==4?0:hash(&p,sizeof(p));Metrics m;int episodes=tr?TRAIN:TEST;
   auto begin=std::chrono::steady_clock::now();U cycle0=thread_cycles();
   for(int i=0;i<episodes;i++)episode(seed,tr?i:i+1000,d,arm,gain,p,t,tr,m);
   U cycles=thread_cycles()-cycle0;double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
   if(tr&&arm!=4)fp.write((char*)&p,sizeof(p));
   if(arm!=4){for(auto&r:p.w)for(float x:r){m.bound+=(x<=.040001||x>=.999999);m.boundden++;}}
   if(!first)std::cout<<",";first=false;
   std::cout<<"{\"seed\":"<<seed<<",\"delay_ms\":"<<d<<",\"arm\":\""<<names[arm]<<"\",\"phase\":\""<<mode
    <<"\",\"wall_s\":"<<wall<<",\"thread_cycles\":"<<cycles<<",\"body_working_object_bytes\":"<<(arm==4?0:sizeof(Body))
    <<",\"params_start\":\""<<std::hex<<initial<<"\",\"params_end\":\""<<(arm==4?0:hash(&p,sizeof(p)))<<std::dec
    <<"\",\"critic\":"<<t.critic<<",\"delta_high_count\":"<<t.high<<",\"delta_circular_ac1_sum\":"<<t.ac1<<",\"m\":";dump(m);std::cout<<"}";
 }std::cout<<"]\n";return 0;
}
