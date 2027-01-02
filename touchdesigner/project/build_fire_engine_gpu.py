# Avatar 3D - cinematic GPU firebending for TouchDesigner.
# Run in the Textport or an Execute DAT. Rebuilds /project1/avatar_fire_engine.
# OSC input: /avatar/fire/* on UDP 7001. Output: transparent RGBA fire_out.

def build_avatar_fire_engine():
    import textwrap

    root = op("/project1")
    if root is None:
        raise RuntimeError("Open a TouchDesigner project containing /project1.")
    old = root.op("avatar_fire_engine")
    if old is not None:
        old.destroy()

    comp = root.create("baseCOMP", "avatar_fire_engine")
    comp.comment = "Avatar 3D | Cinematic GPU fire | OSC 7001"
    osc = comp.create("oscinCHOP", "oscin1")
    osc.par.port = 7001

    shader = comp.create("textDAT", "fire_shader")
    shader.text = textwrap.dedent(r'''
        uniform float uTime;
        uniform vec4 uHand;       // normalized x, y, unused, unused
        uniform vec4 uGesture;    // active, intensity, charge, cast
        uniform vec4 uMotion;     // vx, vy, pinch, open palm
        layout(location = 0) out vec4 fragColor;

        float hash21(vec2 p) {
            p = fract(p * vec2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
        }
        float noise2(vec2 p) {
            vec2 i = floor(p), f = fract(p);
            f = f * f * (3.0 - 2.0 * f);
            return mix(mix(hash21(i), hash21(i + vec2(1,0)), f.x),
                       mix(hash21(i + vec2(0,1)), hash21(i + vec2(1,1)), f.x), f.y);
        }
        float fbm(vec2 p) {
            float v = 0.0, a = 0.5;
            for (int i=0; i<5; ++i) { v += a*noise2(p); p=p*2.03+vec2(17.1,17.1); a*=0.5; }
            return v;
        }
        float flame(vec2 p, float t, float power) {
            float h = p.y;
            float n = fbm(vec2(p.x*8.0+t*0.16,h*3.4-t*0.7));
            float fine = fbm(vec2(p.x*19.0-t*0.3,h*8.0+t));
            float warp = (n-0.5)*(0.12+h*0.11)+(fine-0.5)*0.035;
            float width = (0.035+max(h,0.0)*(0.19+power*0.07))*(1.0-smoothstep(0.5,1.0,h)*0.78);
            float center = warp+sin(h*8.0-t*1.7)*(0.025+h*0.018);
            float body = exp(-pow((p.x-center)/max(width,0.012),2.0)*1.7);
            float tongues = 0.0;
            for (int i=0; i<5; ++i) {
                float f=float(i), off=(f-2.0)*0.046;
                float c=center+off*(0.25+h*1.25)+sin(h*(17.0+f*2.0)-t-f*2.1)*0.018;
                float w=0.012+(1.0-smoothstep(0.0,0.85,h))*0.027;
                float q=exp(-pow((p.x-c)/w,2.0)*1.8);
                q*=smoothstep(-0.02,0.06,h)*(1.0-smoothstep(0.48+f*0.025,0.93,h));
                tongues=max(tongues,q);
            }
            return max(body*0.68,tongues*0.92)*smoothstep(-0.035,0.045,h)
                   *(1.0-smoothstep(0.58+power*0.22,1.10+power*0.20,h))*(0.72+0.28*n);
        }

        void main() {
            vec2 uv=vUV.st, res=uTDOutputInfo.res.zw;
            float aspect=res.x/max(res.y,1.0);
            float active=clamp(uGesture.x,0.0,1.0);
            float power=clamp(uGesture.y+uGesture.z*0.35,0.0,1.0);
            float charge=clamp(uGesture.z,0.0,1.0), cast=clamp(uGesture.w,0.0,1.0);
            float pinch=clamp(uMotion.z,0.0,1.0), palm=clamp(uMotion.w,0.0,1.0);
            vec2 hand=vec2(uHand.x,1.0-uHand.y), p=uv-hand;
            p.x*=aspect;
            vec2 vel=vec2(uMotion.x,-uMotion.y);
            float speed=length(vel);
            vec2 dir=speed>0.06?normalize(vel):vec2(0.0,1.0);
            float t=uTime*2.4+speed*1.7;

            // Main flame column with hand-velocity lean.
            vec2 fp=p; fp.x-=dir.x*max(fp.y,0.0)*(0.16+cast*0.28);
            fp.y+=sin(fp.x*8.0-t)*0.012;
            float fire=flame(fp,t,power)*active;
            float core=flame(fp,t+1.8,power)*exp(-pow(fp.x/0.085,2.0))*active*(0.36+power*0.45);

            // Segmented open-palm shield.
            float r=length(p), a=atan(p.y,p.x);
            float ringR=0.205+sin(t*1.3)*0.009;
            float ringWarp=sin(a*6.0-t*2.4)*0.012+sin(a*13.0+t*1.7)*0.004;
            float arcs=smoothstep(-0.25,0.8,sin(a*4.0-t*2.1+sin(a*7.0)));
            float shield=exp(-pow((r-ringR-ringWarp)/0.018,2.0)*1.7)*arcs*palm*active*(0.55+power*0.45);

            // Pinch/charge orb and corona.
            float orbR=0.035+charge*0.045;
            float orb=exp(-pow(r/max(orbR,0.02),2.0)*2.1)*max(pinch,charge*0.92)*active;
            float corona=exp(-pow((r-orbR*1.45)/0.018,2.0))*max(pinch,charge)*active;

            // Directional cast lance and impact flare.
            float along=dot(p,dir), across=dot(p,vec2(-dir.y,dir.x));
            float lance=exp(-pow(across/max(0.018+max(along,0.0)*0.11,0.015),2.0)*2.0);
            lance*=smoothstep(-0.015,0.08,along)*(1.0-smoothstep(0.52,0.82,along))*cast*active;
            float impact=exp(-pow(length(p-dir*0.54)/0.10,2.0)*2.0)*cast*active*(0.35+0.65*sin(t*3.0)*sin(t*3.0));

            // Hand-driven spiral ribbon.
            float spiralR=r-(0.105+0.022*sin(a*2.0-t*1.6));
            float spiral=exp(-pow(spiralR/0.022,2.0))*(0.5+0.5*sin(a*2.0-t*2.0+fbm(p*18.0)*2.0));
            spiral*=active*smoothstep(0.12,0.65,speed);

            float field=max(fire,max(shield,max(orb,max(lance,max(spiral,impact)))));
            core=max(core,orb*0.95+lance*0.48+shield*0.30+spiral*0.36+corona*0.42);

            // Rising smoke wisps.
            float sn=fbm(vec2(p.x*6.0+t*0.07,p.y*4.0-t*0.25));
            float smoke=exp(-pow((p.x-(sn-0.5)*0.12)/0.11,2.0));
            smoke*=smoothstep(0.38,0.88,p.y)*(1.0-smoothstep(1.0,1.35,p.y))*active*(0.10+power*0.12);

            // Temperature ramp with bright white-hot filaments.
            float heat=clamp(field*(0.92+power*0.22)+core*0.55,0.0,1.35);
            vec3 color=mix(vec3(0.52,0.035,0.004),vec3(1.0,0.19,0.012),smoothstep(0.02,0.34,heat));
            color=mix(color,vec3(1.0,0.72,0.12),smoothstep(0.34,0.76,heat));
            color=mix(color,vec3(1.0,0.97,0.78),smoothstep(0.78,1.15,heat)*clamp(core,0.0,1.0));

            // Sparse drifting ember sparks.
            vec2 cell=floor(uv*vec2(86.0,112.0));
            float seed=hash21(cell);
            float sparkPhase=fract(seed+uTime*(0.20+seed*0.65));
            vec2 sparkPos=(cell+vec2(fract(seed*17.13+uTime*(0.025+seed*0.018)),
                                     fract(seed*7.71+sparkPhase*0.55)))/vec2(86.0,112.0);
            float spark=exp(-pow(length((uv-sparkPos)*vec2(aspect,1.0))/0.0035,2.0));
            spark*=step(0.965,seed)*active*(0.35+power*0.65);

            float glow=exp(-pow(length(p*vec2(1.0,0.8))/(0.25+power*0.10),2.0))*active;
            color+=vec3(1.0,0.24,0.025)*glow*0.20;
            color=max(color,vec3(1.0,0.82,0.40)*spark);
            color=mix(color,vec3(0.12,0.105,0.095),smoke*0.70);
            float alpha=clamp(field*0.92+core*0.28+glow*0.12+spark*0.8+smoke*0.22,0.0,1.0);
            fragColor=TDOutputSwizzle(vec4(clamp(color,0.0,1.0),alpha));
        }
    ''')

    glsl=comp.create("glslTOP","fire_render")
    glsl.par.pixeldat=shader.path
    glsl.par.outputresolution="custom"
    glsl.par.resolutionw=512
    glsl.par.resolutionh=512

    def bind(index,name,values):
        getattr(glsl.par,"vec{}name".format(index)).val=name
        for axis,expr in zip(("x","y","z","w"),values):
            getattr(glsl.par,"vec{}value{}".format(index,axis)).expr=expr

    def ch(name,default):
        return "op('/project1/avatar_fire_engine/oscin1').chan('avatar_fire_{0}')[0] if op('/project1/avatar_fire_engine/oscin1').chan('avatar_fire_{0}') else (op('/project1/avatar_fire_engine/oscin1').chan('avatar_fire_fire_{0}')[0] if op('/project1/avatar_fire_engine/oscin1').chan('avatar_fire_fire_{0}') else {1})".format(name,default)

    bind(0,"uTime",("absTime.seconds","0","0","0"))
    bind(1,"uHand",(ch("x","0.5"),ch("y","0.58"),"0","0"))
    bind(2,"uGesture",(ch("active","0"),ch("intensity","0"),ch("charge","0"),ch("cast","0")))
    bind(3,"uMotion",(ch("vx","0"),ch("vy","0"),ch("pinch","0"),ch("open_palm","0")))

    glsl.nodeX=340
    out=comp.create("nullTOP","fire_out")
    out.inputConnectors[0].connect(glsl.outputConnectors[0])
    out.nodeX=660
    out.viewer=True
    comp.viewer=True

    print("Avatar 3D cinematic GPU fire engine created.")
    print("GLSL TOP: /project1/avatar_fire_engine/fire_render (512x512)")
    print("OSC input: 127.0.0.1:7001 | Output: /project1/avatar_fire_engine/fire_out")
    print("Gestures: hand-following flame, charge orb, open-palm shield, cast lance, spiral.")
    print("Browser bridge and OSC message paths are unchanged.")
    return comp


build_avatar_fire_engine()
