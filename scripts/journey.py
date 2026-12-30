import moderngl as gl, numpy as np, cv2, sys, subprocess, math
from pathlib import Path
g=gl.create_standalone_context(require=430)
full='render' in sys.argv
W,H=(2560,1440) if full else (960,540)
buf=g.texture((W,H),4,dtype='f2')
fb=g.framebuffer([buf],g.depth_renderbuffer((W,H)))
out=g.simple_framebuffer((W,H))
common="""#version 430
uniform float T;
uniform vec3 eye;
uniform mat3 view;
uniform vec4 animal;
uniform float seed;
const float tau=6.2831853;
float h(float x){uint n=floatBitsToUint(x)+98489u;n^=n>>16;n*=0x7feb352du;n^=n>>15;n*=0x846ca68bu;n^=n>>16;return float(n)/4294967296.;}
float sq(float x){return x*x;}
float sat(float x){return clamp(x,0.,1.);}
float noise(vec2 p){
 vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);float k=i.x+157.*i.y;
 return mix(mix(h(k),h(k+1.),f.x),mix(h(k+157.),h(k+158.),f.x),f.y);
}
float cloud(vec2 p){return noise(p)*.55+noise(p*2.1)*.26+noise(p*4.33)*.13+noise(p*9.)*.06;}
vec4 project(vec3 p){
 vec3 q=view*(p-eye);return vec4(q.xy*vec2(.89,1.582),q.z*1.0002-.045,q.z);}
"""
quad="""out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0,1);}
"""
def screen(f):
 p=g.program(vertex_shader=common+quad,fragment_shader=common+'in vec2 uv;out vec4 C;\n'+f)
 return p,g.vertex_array(p,[])
bg=screen("""
void main(){
 vec3 d=normalize(transpose(view)*vec3((uv*2.-1.)/vec2(.89,1.582),1));
 float y=d.y+.14;
 float x=(d.x+.36)/(1.67-y*.87);
 float wave=cloud(vec2(4.*x+T*.12,y*.35));
 float rays=pow(cloud(vec2(x*31.+.25*T,y*.42))*.78+.22*noise(vec2(117.*x-T*.12,y*.15)),3.);
 float sun=exp(-2.8*length(d.xy-vec2(-.38,.64)));
 vec3 c=vec3(.0004,.006,.022)+vec3(.002,.092,.16)*pow(max(.0,y+.32),2.)*(wave+.26);
 c+=sun*vec3(.05,.37,.46)*(.38+wave*wave)+vec3(.06,.6,.7)*rays*(sun*1.4+.12)*smoothstep(-.58,.65,y);
 c+=vec3(.006,.025,.06)*cloud(d.xy*5.+T*.05);
 float f=smoothstep(11.,22.,T)*(1.-smoothstep(30.,42.,T));
 c=mix(c,c*vec3(.38,.68,1.22),f);
 c=mix(c,c*vec3(2.1,.29,.76),smoothstep(31.,45.,T));
 c+=vec3(.11,.023,.014)*smoothstep(43.,56.,T)*exp(-4.*length(d.xy));
 C=vec4(c,1);}
""")
def surface(v,f,n,m):
 p=g.program(vertex_shader=common+"""in vec2 st;out vec2 U;out vec3 P;flat out float id;out float power;
 void main(){float i=float(gl_InstanceID);id=i;U=st;power=1.;float u=st.x,v=st.y;vec3 p;
 """+v+""" P=p;gl_Position=project(p);}""",fragment_shader=common+"""in vec2 U;in vec3 P;flat in float id;in float power;out vec4 C;
 void main(){float u=U.x,v=U.y,i=id;vec3 N=normalize(cross(dFdx(P),dFdy(P)));vec3 V=normalize(eye-P);if(dot(N,V)<0.)N=-N;
 """+f+"""float dist=length(P-eye);
 if(T>5. && C.a==1.){
 float fog=smoothstep(4.,25.,dist);
 C.rgb=mix(C.rgb,vec3(.003,.029,.072)*(.7+.3*N.y),fog*.87);
 C.a*=(1.-smoothstep(17.,26.,dist))*smoothstep(5.,8.,T);if(C.a<.001)discard;}
 }""")
 a=np.mgrid[0:n+1,0:m+1].reshape(2,-1).T/[n,m]
 j=np.arange((n+1)*(m+1)).reshape(n+1,m+1)[:-1,:-1].flatten()[:,None]
 ix=j+[0,1,m+2,0,m+2,m+1]
 return p,g.vertex_array(p,[(g.buffer(a.astype('f4').copy()),'2f','st')],g.buffer(ix.astype('i4')))
shell=surface("""
 float ang=tau*i/14.,a=(u-.5)*tau/14.;
 float b=smoothstep(.26,2.31,T-.034*sin(ang*3.));
 float r=4.74*(1.-v)+.009;
 float folds=cos(a*84.)*.022+cos(a*28.)*.057;
 float z=-1.14*sin(v*1.78)-folds*(1.-v)-.17*cos(3.14*u)*sin(v*3.14);
 float x=r*cos(a)-4.74;
 float w=b*1.39;
 vec2 q=vec2(x*cos(w)-z*sin(w)+4.74,r*sin(a));
 p=vec3(mat2(cos(ang),sin(ang),-sin(ang),cos(ang))*q,x*sin(w)+z*cos(w));
 power=b;
""","""
 float side=min(u,1.-u);
 float fine=noise(vec2(u*230.,v*14.));
 float grain=cloud(vec2(13.*u,132.*v+sin(u*7.)*1.8));
 float phi=dot(N,V);
 vec3 base=mix(vec3(.008,.045,.082),vec3(.16,.59,.51),.5+.44*cos(10.*phi+v*5.+grain*2.));
 base=mix(base,vec3(.74,.44,.32),.56*smoothstep(.55,.95,v+.12*grain));
 float gold=1.-smoothstep(.026,.03,side)+.8*(1.-smoothstep(.004,.008,abs(side-.057)));
 float crest=smoothstep(.976,.996,cos(37.7*u));
 base=mix(base,vec3(.88,.39,.075),sat(gold+.68*crest));
 vec3 L=normalize(vec3(-1.,1.7,-1.)); vec3 R=reflect(-V,N);
 float spec=pow(sat(dot(R,L)),23.)+pow(sat(dot(R,normalize(vec3(.6,.1,-.9)))),66.);
 float seam=exp(-side*66.)+exp(-abs(side-.057)*170.)*.38;
 vec3 col=base*(.21+.86*sat(dot(L,N)))*(.42+.7*grain+.23*fine);
 col+=vec3(1.,.78,.54)*spec*(.32+gold)*(.5+grain)+vec3(.08,.48,.51)*pow(1.-phi,3.);
 col+=vec3(1.,.43,.085)*seam*(.17+3.*exp(-sq((v-1.16+T*.86)*4.)));
 col+=vec3(1.,.6,.25)*exp(-length(P.xy)*5.)*(1.+3.*power);
 C=vec4(col,1.);
""",116,90)

movement="""
 float phase=T*(3.82+.52*cos(seed*6.))+seed*9.;
 float beat=sin(phase-.8);
 float rad=1.+.095*beat;
"""
loc="""
 a=.25+.28*sin(T*1.35+seed*6.);
 p.xy=mat2(cos(a),-sin(a),sin(a),cos(a))*p.xy;
 p.y+=.118*sin(phase-1.3)+.15*(min(T,15.)-3.)*(1.-step(40.,T));
 p.x+=.36*sin(T*1.75+seed*32.);
 p=p*animal.w+animal.xyz;
"""
bell=surface(movement+"""
 float a=tau*u;
 float th=v*1.76;
 float k=sin(th)*(1.+.12*sin(th*2.5));
 float flute=.019*cos(24.*a+.45*sin(6.*th))+.024*cos(8.*a);
 float r=k*(1.+flute*th)*(1.+.12*sin(phase-v*1.8));
 float y=.04+(.86-.09*beat)*cos(th)+v*v*v*(.048*cos(24.*a)+.047*sin(8.*a)+.03*sin(4.*a+phase));
 p=vec3(r*cos(a),y,r*sin(a));power=phase;
"""+loc,"""
 float edge=pow(1.-abs(dot(N,V)),2.);
 float x=u*tau;
 float q=x+.012*sin(v*9.+sin(8.*x))+.0025*sin(34.*v+16.*x);
 float ribs=pow(.5+.5*cos(24.*q),12.);
 float veins=pow(.5+.5*cos(48.*q+3.*sin(12.*v+8.*q)),13.);
 float grain=cloud(vec2(88.*u,26.*v));
 vec2 cells=vec2(109.*u,26.*v);
 float j=floor(cells.x)+floor(cells.y)*171.;
 float dots=exp(-105.*dot(fract(cells)-.5,fract(cells)-.5))*step(.59,h(j));
 float skirt=exp(-abs(v-.975)*78.)+.5*exp(-abs(v-.92)*160.);
 float wave=exp(-sq((v-.5-.5*sin(power-1.))*6.));
 vec3 color=mix(vec3(.52,.032,.15),vec3(1.,.31,.075),grain);
 color=mix(color,vec3(.16,.52,.95),sat(edge*.76+.3*cos(x*8.)));
 color*=.38+grain+edge+wave*.31;
 color+=vec3(1.3,.32,.17)*(ribs*(.25+wave)+veins*.38)*v;
 color+=vec3(1.,.68,.32)*(skirt*3.+dots*5.+.58*pow(.5+.5*cos(x*8.),3.)*(1.-v));
 color+=vec3(.38,.7,1.)*edge*1.35;
 color*=(animal.w>1.||T>40.)?vec3(1.38,.67,.53):mix(vec3(.24,.79,1.),vec3(1.,.42,.38),h(seed))*.56;C=vec4(color, .24+.43*edge+.17*ribs+.28*skirt+.32*dots);
""",420,92)
arms=surface(movement+"""
 float a=i*2.39996;
 float k=h(i+3.);
 bool silk=i<9.;
 float len=silk?2.+k*.8:1.4+k*2.9;
 float w=v*len;
 float phi=a+v*(silk?3.:1.3)+.25*sin(phase*.7-v*6.+a);
 float r=silk?.23+.12*sin(a+v*5.):.83*rad-.22*v;
 float width=silk?.152*(1.-v*.9):.004+k*.005;
 float f=sin(w*24.+a+T*2.)*.077+sin(w*55.-T*3.+a)*.026;
 vec3 dir=vec3(cos(phi),0,sin(phi));
 p=dir*(r+(silk?f*u*u:0.))+vec3(.27*w*sin(1.38*T-1.51*w+seed*2.)+.08*v*sin(5.*w+T+a),-.067-w,.28*w*cos(T-.8*w)+.08*sin(w*3.+a));
 p+=vec3(cos(phi+.9),.2*sin(w*23.),sin(phi+.9))*(u-.5)*width*2.;
 power=k;
"""+loc,"""
 float f=pow(abs(u*2.-1.),3.);
 vec3 c=mix(vec3(1.,.13,.065),vec3(.77,.36,.85),power);
 if(i<9.)c*=.26+f*2.+abs(dot(N,V))*.42;
 else c*=.72+2.*pow(.5+.5*cos(v*102.+i*27.),24.);
 c*=(animal.w>1.||T>40.)?vec3(.75,.36,.36):mix(vec3(.12,.56,.82),vec3(.67,.21,.26),h(seed))*.49;C=vec4(c*(1.-v*.56),(.72-.55*v)*(.64+f));
""",6,154)
specks=surface("""
 float a=i*7.;
 p=vec3(24.*h(a)-12.,13.*h(a+1.)-6.5,24.*h(a+2.)-5.+max(0.,eye.z-3.));
 p.xy+=vec2(.14*sin(i+T),min(T,7.)*(.04+.16*h(a+7.))+sin(.61*T+i)*.41);
 power=h(a+4.);
 p+=transpose(view)*vec3((st-.5)*(.015+.051*pow(power,5.)+.012*max(0.,2.-distance(p,eye))),0.);
""","""
 float d=length(U-.5);
 float alpha=exp(-26.*d*d)+.4*exp(-800.*sq(d-.31));
 C=vec4(mix(vec3(.18,.75,1.),vec3(1.,.55,.12),step(.85,power)),alpha*.86*smoothstep(.35,1.7,length(P-eye)));
""",1,1)
post=screen("""
uniform sampler2D scene;
void main(){
 vec2 p=uv-.5;
 vec3 c=texture(scene,uv).rgb;
 vec3 bloom=vec3(0.);
 for(int j=0;j<32;j++){
 float f=float(j);float a=f*2.4;vec2 q=vec2(cos(a)*.563,sin(a))*pow((f+.4)/32.,2.)*.084;
 vec3 o=textureLod(scene,uv+q,2.+f*.146).rgb;
 bloom+=max(o-.115,0.);
 }
 c+=bloom*.018;
 c*=1.27-.95*dot(p,p);
 c=1.-exp(-c*1.35);
 c=pow(c,vec3(.53));
 c*=1.-smoothstep(59.,60.,T);C=vec4(c+.015*(h(dot(gl_FragCoord.xy,vec2(11.,719.)))-.5),1.);
}
""")
buf.repeat_x=buf.repeat_y=False
def norm(v):return v/np.linalg.norm(v)
fish=surface("""
 float k=h(9.*i), l=h(9.*i+1.),a=h(9.*i+2.)*tau;
 float t=T-13.;
 float f=(k-.5)*2.;
 float angle=a+t*.65;
 float x=f*14.+t*3.75;
 vec3 center=vec3(x,1.9*sin(.36*x-t*.4)+sin(angle)*l*2.6,25.+f*5.+6.+t*1.75+cos(angle)*l*3.);
 if(seed>0.){
 float z=55.+f*14.+t*.48;
 float q=t*.66+f*6.5;
 center=vec3(cos(q)*4.35+l*cos(a)*1.26,1.+sin(q)*3.48+l*sin(a)*1.22,z);}
 float y=sin(tau*v),z=cos(tau*v);
 float r=pow(max(.0,sin(3.14159*u)),.79)*(.27-.24*u)+max(0.,u-.8)*.91;
 float flick=sin(T*12.+i*1.9-u*6.)*u*u*.27;
 p=vec3(.5-u+.119*smoothstep(.8,1.,u)*(1.-abs(y)),r*y,r*z*mix(.64,.07,smoothstep(.72,.91,u))+flick)*(.225+h(i)*.33);
 float dir=seed>0.?t*.66+f*6.5+1.57:atan(.58*cos(.36*x-t*.4)+.31*cos(angle));
 p.xy=mat2(cos(dir),sin(dir),-sin(dir),cos(dir))*p.xy;
 p*=seed>0.?smoothstep(13.,16.,T)*(1.-smoothstep(30.,33.,T)):smoothstep(6.,8.5,T);p+=center; power=l;
""","""
 float shine=pow(max(dot(reflect(-V,N),normalize(vec3(-.3,1.,-.26))),0.),11.);
 vec3 c=mix(vec3(.035,.34,.46),vec3(1.,.44,.07),step(.39,power));
 c*=.18+.76*abs(N.y)+.61*pow(1.-dot(N,V),2.);
 c+=vec3(1.,.88,.53)*(shine*3.+.78*smoothstep(.82,1.,u));
 c+=vec3(.64,.85,.8)*exp(-sq(sin(v*tau)*11.));
 if(sq((u-.19)*6.)+sq((sin(v*tau)-.24)*1.12)<.107)c=vec3(.009,.017,.035);
 C=vec4(c,1.);
""",16,10)
garden=surface("""
 float a=h(i*9.)*tau,k=h(i*9.+1.),l=h(i*9.+2.);
 float z=14.+k*35.;
 float x=(i<490.?1.:-1.)*(3.2+9.*l)+1.35*sin(z*.47);
 float tall=2.1+8.*h(3.+i*9.);
 float w=sin(v*3.14159)*(.1+.42*h(i))*sin(1.57*u);
 float q=v*tall*.88+T*1.52+z;
 p=vec3(x,-5.+v*tall,z)+vec3(sin(q)*.41+sin(a)*v*1.3,.13*cos(q*2.),cos(q)*.32)*v;
 p+=vec3(cos(a+v*3.5),.12*cos(v*43.),sin(a+v*3.5))*(u-.5)*sin(v*3.14)*(.3+.8*l);
 power=h(i*9.+6.);
""","""
 float edge=pow(abs(2.*u-1.),5.);
 vec3 c=mix(vec3(.012,.21,.24),vec3(.68,.106,.055),step(.69,power));
 c*=.09+.32*abs(N.y)+.34*edge+.2*pow(abs(cos(v*59.+u*3.)),6.);
 c+=vec3(.26,.94,.82)*(.34*exp(-sq((u-.5)*35.))+.55*edge)*v*v;
 c+=vec3(1.,.52,.086)*pow(v,13.)*1.9;
 C=vec4(c,1.);
""",6,54)
reef=surface("""
 float a=tau*u,k=h(4.*i),l=h(4.*i+1.);
 float z=14.+i*.23;
 float x=(mod(i,2.)<1.?1.:-1.)*(5.8+5.*l)+1.2*sin(z*.47);
 float r=(1.3+2.1*k)*pow(1.001-v,.36)*(.85+.15*sin(7.*a+v*4.)+.1*cos(22.*a));
 p=vec3(x+r*cos(a),-9.+v*(7.+9.*h(4.*i+2.)),z+r*sin(a));
""","""
 float q=cloud(P.xy*1.85+P.z);
 vec3 c=mix(vec3(.005,.013,.032),vec3(.012,.12,.13),q)*(.28+abs(N.y));
 c+=vec3(.07,.35,.36)*pow(1.-dot(V,N),4.)*.32;
 C=vec4(c,1.);
""",48,24)
ray=surface("""
 float x=u*2.-1.,k=abs(x),a=v*tau;
 float j=T*2.25-2.9*k;
 float width=2.47*pow(1.-k,.86);
 float z=width*cos(a)+2.5*k-.92*sin(k*3.14);
 float y=.51*sin(a)*pow(1.-k,2.)+2.26*pow(k,1.65)*sin(j+.22*z)+.23*sin(k*6.);
 p=vec3(x*6.4,y,z);
 if(i>=1. && i<3.){
 float side=i==1.?1.:-1.;
 p=vec3(side*(.71+.33*sin(u*4.3)+.13*cos(a)),.23*sin(a)+.45*u*u,-1.15-u*2.25);}
 if(i>=3.) p=vec3(.08*cos(a)*(1.-u)+.86*u*sin(T*2.-u*6.),.07*sin(a)*(1.-u)-.7*u,1.8+8.*u);
 float b=.31*sin(T*.91+seed)+.12;
 p.xy=mat2(cos(b),sin(b),-sin(b),cos(b))*p.xy;
 p=p*animal.w+animal.xyz;
""","""
 float k=abs(2.*u-1.);
 float rim=pow(1.-dot(N,V),2.);
 float ridge=pow(abs(cos(tau*v)),24.);
 float l=sin(36.*k+sin(v*tau)*3.+sin(7.*k+T)*.43);
 float spots=pow(sat(.5+.5*sin(137.*k+3.*cos(24.*v)))*sat(.5+.5*cos(104.*v+sin(k*51.))),7.);
 vec3 c=mix(vec3(.008,.025,.093),vec3(.012,.31,.42),.24+.26*l+.1*sin(117.*k)+.33*rim);
 c+=vec3(.23,.9,1.)*(spots*1.7+.41*pow(abs(l),22.)+.36*rim);
 c+=vec3(1.,.48,.12)*(.86*ridge+.25*pow(abs(cos(16.*k)),32.));
 if(i>0.)c=mix(vec3(.014,.12,.2),vec3(.28,1.,.93),rim+.2);
 C=vec4(c,1.);
""",240,92)

orrery=surface("""
 float level=floor(i/9.),j=mod(i,9.);
 float a=tau*u, b=tau*v;
 float phase=T*(.26+.056*level)*cos(j*3.14)+1.8*level;
 float R=3.25+.42*sin(1.25*level+T*.92)+.28*j;
 float wobble=(j>2.?cos(a*(6.+2.*mod(j,4.))+phase*3.)*.46:.0);
 float r=(j<2.?.113:.047)*(1.+.16*cos(88.*a));
 if(j==2.)r=.124*(.2+.8*pow(sat(.5+.5*cos(60.*a)),.5));
 float D=R+r*cos(b)+wobble;
 p=vec3(D*cos(a),D*sin(a),.5*sin(a*5.+phase*3.)+r*sin(b)+j*.11);
 float angle=.39*sin(phase);
 p.xz=mat2(cos(angle),sin(angle),-sin(angle),cos(angle))*p.xz;
 p+=vec3(1.28*sin(level*1.18),.8*cos(level*.8),81.+level*4.4);
 power=phase;
""","""
 float j=mod(i,9.),a=u*tau;
 float streak=pow(.5+.5*cos(4.*a+power*5.),12.);
 float glint=pow(sat(dot(reflect(-V,N),normalize(vec3(-.32,.8,-.26)))),12.);
 vec3 c=mix(vec3(1.,.42,.07),vec3(.055,.78,.85),step(4.5,j));
 c*=.14+.61*abs(N.y)+.42*pow(1.-dot(N,V),2.)+streak*2.4;
 if(j==2.)c+=vec3(1.,.74,.32)*pow(sat(.5+.5*cos(60.*a)),4.)*3.;
 c+=glint*vec3(2.,1.47,.7);
 C=vec4(c,1.);
""",768,12)
flower=surface("""
 float tier=floor(i/21.);
 float a=tau*(mod(i,21.)/21.)+tier*.15+T*(.09-.051*tier);
 float q=smoothstep(46.5+tier*1.13,53.5+tier*.92,T);
 float angle=.14+q*(1.46-.29*tier)+.074*sin(T*2.+a*5.);
 float k=sin(3.14159*v);
 float r=1.2+sin(angle)*v*(7.8-tier*1.51);
 float w=(u-.5)*2.*k*(1.19-.21*tier);
 float z=-cos(angle)*v*(6.3-1.2*tier)-.38*k+.54*w*w+.05*sin(57.*u)*k;
 p=vec3(r*cos(a)-w*sin(a),r*sin(a)+w*cos(a),135.+z-tier*.32);
 power=tier;
""","""
 float edge=pow(abs(2.*u-1.),7.);
 float r=pow(sat(cos(56.55*u+sin(v*3.14))),9.);
 vec3 c=mix(vec3(.043,.18,.3),vec3(.82,.091,.13),.5*power);
 c*=.21+.62*abs(N.y)+.75*pow(1.-dot(N,V),3.);
 c+=vec3(1.,.62,.21)*(edge*.91+r*.18+exp(-sq((u-.5)*66.))*.8)*(.75+.59*sin(T*3.-v*9.+power));
 c+=vec3(.18,.68,.87)*v*v;
 C=vec4(c,1.);
""",64,84)
pearl=surface("""
 float a=u*tau,b=v*3.1415926;
 p=vec3(cos(a)*sin(b),cos(b),sin(a)*sin(b));
 p=p*(1.32+.065*sin(T*4.))+vec3(0,0,132.-smoothstep(52.,59.,T)*2.);
""","""
 float rim=pow(1.-sat(dot(N,V)),.7);
 vec3 R=reflect(-V,N);
 vec3 col=.55+.45*cos(vec3(1.,3.,5.)+cloud(R.xy*2.+T*.09)*6.+rim*5.);
 vec3 c=mix(vec3(.16,.43,.54),col,.53)+vec3(1.,.73,.45)*rim;
 c+=vec3(1.3,.84,.47)*pow(sat(dot(R,normalize(vec3(-.5,.7,-.8)))),19.)*2.;
 c+=vec3(.9,.62,.43)*pow(sat(dot(-V,N)*-1.),20.)*(.13+.13*sin(T*3.));
 c+=vec3(.28,.71,.89)*pow(sat(cos(32.*R.x+noise(R.xy*4.+T*.5)*8.)),9.)*.38;
 float clear=smoothstep(49.,54.,T)*smoothstep(.03,.78,dot(N,V));c=mix(c*.51,vec3(.008,.062,.126)+.08*col,clear);C=vec4(c,1.);
""",210,120)
from scipy.interpolate import PchipInterpolator
path=PchipInterpolator([5,6.8,10,14,19,23,27,31,35,40,45,49,54,58,60],
[[2.846,2.39,-.11,.198],[4.7,2.79,.11,.06],[13.,-.5,-.2,-.3],[23.,.75,-.22,.23],[36.,-1.,.6,-.23],[46.,.7,.48,.01],[56.,.3,-.54,.34],[68.,-.37,-.22,-.09],[78.,0,.26,0],[93.,0,0,0],[109.,0,0,0],[119.,-.5,.86,0],[124.,1.68,-.81,-.17],[126.55,-.13,.05,.07],[126.2,0,0,0]])
def smooth(x):
 x=min(max(x,0),1)
 return x*x*(3-2*x)


def frame(t):
 a=min((t-.49*math.sin(min(t/3.65,1)*math.pi))/3.65,1)
 z=-6.25+8.75*(a+a*a-a*a*a)+.19*max(t-3.65,0.)**2
 eye=np.array([.24*math.sin(t*1.64)+(.5*(t-2.6+math.sqrt((t-2.6)**2+.18)))*.89,.17*math.cos(t*1.1)-.23,z])
 
 d=norm(np.array([.12*math.sin(t*1.7),.03+.58*min(1,t/3),1.+6.6*min(1,t/2.)])-eye)
 roll=.24*math.sin(t*1.55-.5)
 if t>5:
  z,x,y,roll=path(t)
  eye=np.array([x,y,z])
  if 34<t<48:
   q=(z-81)/4.4
   eye+=np.array([1.28*math.sin(q*1.18),.8*math.cos(q*.8),0])*smooth((t-34)/2)*smooth((48-t)/2)
  focus=np.array([0.,.08,z+7.])
  focus+=np.array([1.65*math.sin(t*.96),1.38*math.sin(t*.95),0])*smooth((t-9)/3)*smooth((21-t)/4)
  m=smooth((t-18)/5)*smooth((30-t)/2.2)
  focus[1]+=m*(1.32+1.86*smooth((t-23)/5))
  end=smooth((t-45)/5)
  focus=focus*(1-end)+np.array([0,0,132.-smooth((t-52)/7)*2])*end
  d=norm((1-smooth((t-5)/3.3))*norm(np.array([.12*math.sin(t*1.7),.61,7.6])-eye)+smooth((t-5)/3.3)*norm(focus-eye))
  roll+=math.tau*smooth((t-34)/12)
 right=norm(np.cross([math.sin(roll),math.cos(roll),0],d))
 view=np.stack([right,np.cross(d,right),d]).T.astype('f4').copy()
 def draw(pair,n=1,**opt):
  p,o=pair
  for k,v in dict(T=t,eye=tuple(eye),**opt).items():
   if k in p:p[k].value=v
  if 'view' in p:p['view'].write(view.tobytes())
  o.render(vertices=3 if pair in (bg,post) else -1,instances=n)
 fb.use();fb.clear();g.enable_only(0);draw(bg)
 g.enable(gl.DEPTH_TEST)
 if z<.1:draw(shell,14)
 g.enable(gl.BLEND);g.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
 if 5<t<31:
  draw(reef,160);draw(garden,980)
 if 6<t<25:draw(fish,380,seed=0.)
 if 13<t<33:draw(fish,355,seed=1.)
 if 15<t<35:
  for j in range(4):
   if j==0: an=(2.7*math.sin((t-25)*.54),2.41+.61*math.cos(1.29*t),60.-(t-26)*.57,1.)
   else: an=((-1)**j*(j+3.)+math.sin(t*.84+j),1.+j+math.sin(t+j),63.+j*2.-(t-26)*.53,.32+.042*j)
   draw(ray,4,animal=an,seed=j*2.)
 if 24<t<49:draw(orrery,72)
 if 38<t:draw(flower,63);draw(pearl)
 g.enable(gl.BLEND);fb.depth_mask=False
 g.blend_func=gl.SRC_ALPHA,gl.ONE
 draw(specks,4900)
 for j,an in enumerate(group):
  if t>5:
   x,y,az,w=an
   if t>20:continue
   if j==len(group)-2:x+=2.1*smooth((t-5)/1.45)
   if j==len(group)-1:x-=.81*max(0,t-5)**1.4
   an=(x,y,az,w)
   if az<z-5.:continue
  g.blend_func=gl.SRC_ALPHA,gl.ONE
  draw(arms,65 if j==len(group)-1 else 22,animal=an,seed=(25 if j==len(group)-1 else j)*.61)
  g.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
  draw(bell,animal=an,seed=(25 if j==len(group)-1 else j)*.61)
 if t>50:
  g.disable(gl.DEPTH_TEST)
  an=(0.,.38,132.-smooth((t-52)/7)*2.,.51*smooth((t-50)/3.8))
  g.blend_func=gl.SRC_ALPHA,gl.ONE
  draw(arms,65,animal=an,seed=15.25)
  g.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
  draw(bell,animal=an,seed=15.25)
 fb.depth_mask=True
 out.use();g.enable_only(0);buf.build_mipmaps();buf.use();draw(post)
 return np.frombuffer(out.read(components=3),np.uint8).reshape(H,W,3)[::-1,:,::-1].copy()
rng=np.random.default_rng(42)
group=[(rng.uniform(-12,12),rng.uniform(-5,7),rng.uniform(14,29),rng.uniform(.23,.66)) for _ in range(21)]
group+=[(-4.4,1.35,10,.67),(3.6,-1.,9,.58),(4.5,2.45,12,.86),(-2.12,-1.3,8,.43),(-3.12,1.13,3.65,.98),(3.48,-.65,4.21,.74),(.15,.84,7.6,1.32)]

if not full:
 ts=list(map(float,sys.argv[1:]))
 samples=[]
 for t in ts:
  im=frame(t)
  cv2.imwrite(f'key{t:g}.jpg',im)
  samples.append(cv2.resize(im,(352,198),interpolation=cv2.INTER_AREA))
 cv2.imwrite('sheet.jpg',np.vstack([np.hstack(samples[k:k+3]) for k in range(0,len(samples),3)]))
else:
 start,end=map(int,sys.argv[2:4])
 proc=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 2560x1440 -r 30 -i - -vf scale=1920:1080:flags=lanczos -c:v libx264 -preset fast -crf 14 -pix_fmt yuv420p shot{start}.mp4'.split(),stdin=subprocess.PIPE)
 for i in range(start*30,end*30):
  proc.stdin.write(cv2.addWeighted(frame(i/30),.5,frame((i+.38)/30),.5,0).tobytes())
  if i%150==0:print(i,flush=True)
 proc.stdin.close();assert proc.wait()==0



