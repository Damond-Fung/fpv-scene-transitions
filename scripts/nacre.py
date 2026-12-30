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
 C=vec4(c,1);}
""")
def surface(v,f,n,m):
 p=g.program(vertex_shader=common+"""in vec2 st;out vec2 U;out vec3 P;flat out float id;out float power;
 void main(){float i=float(gl_InstanceID);id=i;U=st;power=1.;float u=st.x,v=st.y;vec3 p;
 """+v+""" P=p;gl_Position=project(p);}""",fragment_shader=common+"""in vec2 U;in vec3 P;flat in float id;in float power;out vec4 C;
 void main(){float u=U.x,v=U.y,i=id;vec3 N=normalize(cross(dFdx(P),dFdy(P)));vec3 V=normalize(eye-P);if(dot(N,V)<0.)N=-N;
 """+f+"}")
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
 p.y+=.118*sin(phase-1.3)+.15*(T-3.);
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
 color*=animal.w>1.?vec3(1.38,.67,.53):mix(vec3(.24,.79,1.),vec3(1.,.42,.38),h(seed))*.56;C=vec4(color, .24+.43*edge+.17*ribs+.28*skirt+.32*dots);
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
 c*=animal.w>1.?vec3(.75,.36,.36):mix(vec3(.12,.56,.82),vec3(.67,.21,.26),h(seed))*.49;C=vec4(c*(1.-v*.56),(.72-.55*v)*(.64+f));
""",6,154)
specks=surface("""
 float a=i*7.;
 p=vec3(24.*h(a)-12.,13.*h(a+1.)-6.5,24.*h(a+2.)-5.);
 p.xy+=vec2(.14*sin(i+T),T*(.04+.16*h(a+7.)));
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
 C=vec4(c+.015*(h(dot(gl_FragCoord.xy,vec2(11.,719.)))-.5),1.);
}
""")
buf.repeat_x=buf.repeat_y=False
def norm(v):return v/np.linalg.norm(v)
def frame(t):
 a=min((t-.49*math.sin(min(t/3.65,1)*math.pi))/3.65,1)
 z=-6.25+8.75*(a+a*a-a*a*a)+.19*max(t-3.65,0.)**2
 eye=np.array([.24*math.sin(t*1.64)+(.5*(t-2.6+math.sqrt((t-2.6)**2+.18)))*.89,.17*math.cos(t*1.1)-.23,z])
 
 d=norm(np.array([.12*math.sin(t*1.7),.03+.58*min(1,t/3),1.+6.6*min(1,t/2.)])-eye)
 roll=.24*math.sin(t*1.55-.5)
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
 g.enable(gl.BLEND);fb.depth_mask=False
 g.blend_func=gl.SRC_ALPHA,gl.ONE
 draw(specks,4900)
 for j,an in enumerate(group):
  g.blend_func=gl.SRC_ALPHA,gl.ONE
  draw(arms,65 if j==len(group)-1 else 22,animal=an,seed=(25 if j==len(group)-1 else j)*.61)
  g.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA
  draw(bell,animal=an,seed=(25 if j==len(group)-1 else j)*.61)
 fb.depth_mask=True
 out.use();g.enable_only(0);buf.build_mipmaps();buf.use();draw(post)
 return np.frombuffer(out.read(components=3),np.uint8).reshape(H,W,3)[::-1,:,::-1].copy()
rng=np.random.default_rng(42)
group=[(rng.uniform(-12,12),rng.uniform(-5,7),rng.uniform(14,29),rng.uniform(.23,.66)) for _ in range(21)]
group+=[(-4.4,1.35,10,.67),(3.6,-1.,9,.58),(4.5,2.45,12,.86),(-2.12,-1.3,8,.43),(-3.12,1.13,3.65,.98),(3.48,-.65,4.21,.74),(.15,.84,7.6,1.32)]
if not full:
 for i in [0,30,54,80,117,149]:cv2.imwrite(f'p{i}.jpg',frame(i/30))
else:
 proc=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 2560x1440 -r 30 -i - -vf scale=1920:1080:flags=lanczos -c:v libx264 -preset fast -crf 14 -pix_fmt yuv420p silent.mp4'.split(),stdin=subprocess.PIPE)
 for i in range(150):
  proc.stdin.write(cv2.addWeighted(frame(i/30),.5,frame((i+.38)/30),.5,0).tobytes())
  if i%15==0: print(i,flush=True)
 proc.stdin.close();assert proc.wait()==0







