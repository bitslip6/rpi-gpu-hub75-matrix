
#define T iTime
#define PI 3.1415926


mat2 rotate2D(float a){
  float c = cos(a);
  float s = sin(a);
  return mat2(c,s,-s,c);
}


float map(vec2 p){
  float res = 0.;
  float freq = 1.;
  mat2 rot = rotate2D(5.);
  vec2 offset = vec2(0);  // 魔法
  vec2 q = p*1.2;
  float dist = length(p);
  // float dist = length(abs(p) - vec2(cos(T), sin(T))*1.);
  for(float i=0.;i<14.;i++){
    q *= rot;
    offset *= rot;
    p = q * freq - offset;

    p += sin(dist * .8 - T*1.)*1.2;
    // p += dist;
    // p += T;


    float n = dot(cos(p), vec2(1.));

    res += n * .2 / freq;

    freq *= 1.2;
    offset -= sin(p);
  }

  // return res ;
  return smoothstep(-.8, .8, res);
}


void mainImage( out vec4 O, in vec2 I ){
  O.rgb *= 0.;
  vec2 R = iResolution.xy;
  vec2 uv = (I*2.-R)/R.y;
  vec2 uv0 = uv;
  uv *= 8.;

  O.rgb = vec3(.2,.3,.6);

  float e = .1 * dot(cos(uv0*11.+2.+T*3.), vec2(2.2));
  float r = map(uv+e);
  float g = map(uv);
  float b = map(uv-e);

  O.rgb += vec3(r,g,b)*.7;
}
