import { side, bottom } from "./sides.js"

// Orthographic rays in frame coordinates (inches, +Z toward viewer).
// The front canvas supplies the mitered wood and cropped artwork textures.
const fragment = `#version 300 es
precision highp float;
uniform vec2 viewport, offset, halfSize, angle;
uniform float pixels, face, depth, recess, glazing;
uniform vec3 wallColor;
uniform sampler2D design, wood, sideStock, bottomStock;
out vec4 color;

vec3 sampleRoom(vec3 ray){
  vec2 uv=ray.xy/max(.01,ray.z);
  vec2 window=abs(uv-vec2(.46,.24));
  float pane=(1.-smoothstep(.20,.26,window.x))*(1.-smoothstep(.45,.53,window.y));
  pane*=.5+.5*smoothstep(.005,.035,window.x);
  return vec3(.12,.13,.14)+pane*vec3(.85,.93,1.);
}

float noise(vec2 p){
  return fract(52.982*fract(dot(p,vec2(.06711,.005837))));
}
// Compute the texture footprint before rays branch; implicit derivatives in
// the selective supersampling paths can leave a dotted rectangle on Metal.
vec2 designDx, designDy;
vec3 sampleDesign(vec2 pos){
  return textureGrad(design,.5+pos/(2.*halfSize),designDx,designDy).rgb;
}
// Intersect the outer stock, then continue rays through the sight opening.
vec3 shade(vec2 front, vec2 slope, vec3 ray){
  vec3 eye=-ray;
  vec2 inside=halfSize-face;
  float lip=depth-recess;
  vec2 paper=front+slope*lip;
  vec2 wall=front+slope*(depth+.09);
  vec2 inv=1./max(abs(slope),vec2(.000001));
  vec2 entry=(-sign(slope+1e-8)*front-halfSize)*inv;
  float t=max(0.,max(entry.x,entry.y));
  vec2 hit=front+t*slope;
  vec3 light=normalize(vec3(-.66,.95,1.));
  float grain=noise(gl_FragCoord.xy)-.5;
  vec3 result;
  if(t>depth || any(greaterThan(abs(hit),halfSize+.0001))){
    // Integrate visibility of a rectangular area light against the silhouette.
    vec2 delta=wall+light.xy/light.z*(depth+.09);
    float penumbra=.64*depth+.08;
    vec2 shadow=1.-smoothstep(halfSize-penumbra,halfSize+penumbra,abs(delta));
    float dist=length(max(abs(wall)-halfSize,0.));
    float occlusion=.22*exp(-dist*2./depth)+.28*shadow.x*shadow.y;
    float falloff=length(gl_FragCoord.xy/viewport-vec2(.24,.84));
    result=wallColor*(1.-occlusion-.17*falloff)+grain*.023;
  }else if(t>0.){
    bool side=entry.x>entry.y;
    // Match the canvas axes, including the Y flip on upload.
    vec2 uv=.5+hit/(2.*halfSize);
    vec3 albedo=side?texture(sideStock,vec2(t/depth,uv.y),-1.).rgb
                    :texture(bottomStock,vec2(uv.x,1.-t/depth),-1.).rgb;
    result=albedo*(side?.68:.49)*(.96-.18*t/depth);
  }else if(any(greaterThanEqual(abs(front),inside))){
    vec2 rim=halfSize-abs(front);
    float edge=min(rim.x,rim.y);
    vec2 dir=rim.x<rim.y?vec2(sign(front.x),0.):vec2(0.,sign(front.y));
    // The inner bevel ends at the opening's corners, not the edge of the stock.
    vec2 toOpening=clamp(front,-inside,inside)-front;
    float innerEdge=length(toOpening);
    if(innerEdge<edge){
      edge=innerEdge;
      dir=toOpening/max(innerEdge,.000001);
    }
    vec3 n=normalize(vec3(dir*(1.-smoothstep(0.,.045,edge)),1.));
    vec3 albedo=sampleDesign(front);
    float shine=pow(max(dot(reflect(-light,n),eye),0.),24.);
    result=albedo*(.73+.46*max(dot(n,light),0.))+.19*shine;
  }else{
    if(any(greaterThan(abs(paper),inside))){
      vec2 exitDepth=(inside-sign(slope)*front)*inv;
      float z=min(exitDepth.x,exitDepth.y);
      vec2 pos=front+z*slope;
      result=texture(wood,vec2(.5+(exitDepth.x<exitDepth.y?pos.y:pos.x)/19.,z/9.)).rgb*.53;
    }else{
      result=sampleDesign(paper);
      vec2 lightHit=paper+light.xy/light.z*lip;
      vec2 visibility=1.-smoothstep(inside-.6*lip,inside+.6*lip,abs(lightHit));
      result*=.78+.22*visibility.x*visibility.y;
    }
    if(glazing>0.){
      vec3 reflected=reflect(ray,vec3(0.,0.,1.));
      reflected.xy+=paper/35.;
      float fresnel=.042+.9*pow(1.-eye.z,5.);
      result=sqrt(mix(result*result,pow(sampleRoom(reflected),vec3(2.)),fresnel));
    }
  }
  return result;
}

void main(){
  vec2 screen=gl_FragCoord.xy-viewport*.5;
  vec2 p=(screen-offset)/pixels;
  float a=angle.x,b=angle.y;
  mat3 turn=mat3(cos(a),0.,sin(a),0.,1.,0.,-sin(a),0.,cos(a))*
    mat3(1.,0.,0.,0.,cos(b),-sin(b),0.,sin(b),cos(b));
  vec3 origin=turn*vec3(p,0.);
  vec3 ray=turn*vec3(0.,0.,-1.);
  vec2 slope=ray.xy/(-ray.z);
  vec2 front=origin.xy+origin.z*slope;

  // Supersample the frame, skipping pixels fully on the wall or artwork.
  vec2 dx=dFdx(front),dy=dFdy(front);
  designDx=dx/(2.*halfSize);
  designDy=dy/(2.*halfSize);
  vec2 pad=abs(dx)+abs(dy);
  bool wall=any(greaterThan(abs(front),halfSize+abs(slope)*depth+pad));
  bool art=all(lessThan(abs(front)+abs(slope)*depth+pad,halfSize-face));
  if(wall || art){
    color=vec4(shade(front,slope,ray),1.);
  }else{
    vec2 u=(dx+3.*dy)/8.,v=(3.*dx-dy)/8.;
    vec3 sum=shade(front+u,slope,ray)+shade(front-u,slope,ray)
            +shade(front+v,slope,ray)+shade(front-v,slope,ray);
    color=vec4(sum*.25,1.);
  }
}`

export function lighting(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false })
  if (!gl) throw Error("WebGL 2 is unavailable")
  const program = gl.createProgram()
  function compile(type, source) {
    const shader = gl.createShader(type)
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program, shader)
  }
  compile(
    gl.VERTEX_SHADER,
    `#version 300 es
 void main(){
 vec2 v=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(v*2.-1.,0.,1.);
 }`,
  )
  compile(gl.FRAGMENT_SHADER, fragment)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  const loc = (name) => gl.getUniformLocation(program, name)
  const textures = ["design", "wood", "sideStock", "bottomStock"].map((name, i) => {
    gl.activeTexture(gl.TEXTURE0 + i)
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
    if (name !== "wood") {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    }
    gl.uniform1i(loc(name), i)
    return (image) => {
      gl.activeTexture(gl.TEXTURE0 + i)
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image)
      gl.generateMipmap(gl.TEXTURE_2D)
    }
  })
  return {
    upload(front, wood) {
      textures[0](front)
      textures[1](wood)
      textures[2](side)
      textures[3](bottom)
    },
    draw(d, g, ratio, x, y, yaw, pitch) {
      const resolution = Math.min(devicePixelRatio, 2)
      const width = Math.round(canvas.clientWidth * resolution),
        height = Math.round(canvas.clientHeight * resolution)
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
      }
      gl.viewport(0, 0, width, height)
      gl.uniform2f(loc("viewport"), width, height)
      gl.uniform2f(loc("offset"), x * resolution, -y * resolution)
      gl.uniform2f(loc("halfSize"), g.outer[0] / 2, g.outer[1] / 2)
      gl.uniform2f(loc("angle"), (yaw * Math.PI) / 180, (pitch * Math.PI) / 180)
      gl.uniform1f(loc("pixels"), ratio * resolution)
      gl.uniform1f(loc("face"), d.face)
      gl.uniform1f(loc("depth"), d.depth)
      gl.uniform1f(loc("recess"), d.recess)
      gl.uniform1f(loc("glazing"), d.glass)
      if (document.documentElement.dataset.theme === "dark")
        gl.uniform3f(loc("wallColor"), 0.255, 0.28, 0.27)
      else gl.uniform3f(loc("wallColor"), 0.988, 0.974, 0.936)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    },
  }
}
